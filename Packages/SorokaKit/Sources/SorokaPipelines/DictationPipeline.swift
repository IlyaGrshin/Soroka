import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaText

public struct DictationOptions: Sendable {
    public var language: Language = .ru
    public var removeFillers = true
    public var removeDiscourseFillers = false
    /// Recognize finished segments while the key is still held.
    public var incremental = true
    public var minPause: Double = 0.35
    public var minSegment: Double = 1.5
    /// Start recognizing the uncommitted tail as soon as this much silence follows speech, before the key is released.
    /// If no new speech arrives before release, the speculative result is used and the tail costs ~0 ms.
    public var speculativeTail = true
    public var speculativePause: Double = 0.15
    /// While speech continues without pauses, refresh the partial hypothesis this often (seconds of audio).
    public var partialInterval: Double = 1.0

    public init() {}
}

/// Finalized text, delivered while the key is still held so the app can insert it immediately.
/// Segments arrive strictly in audio order, already post-processed (fillers removed).
public struct DictationSegment: Sendable {
    public var index: Int
    public var text: String
    /// When the segment was cut (pause detected / key released) — start of its "cut → inserted" latency.
    public var cutAt: Timestamp
}

/// Live dictation output while the key is held.
public enum DictationEvent: Sendable {
    /// Final text for a segment: insert into the field now. Delivered strictly in audio order.
    case segment(DictationSegment)
    /// Current hypothesis for the not-yet-final tail (may still change): show in a HUD, never insert.
    /// Empty text clears the HUD (the tail became final or there is nothing pending).
    case partial(String)
}

public struct DictationResult: Sendable {
    public var rawText: String
    public var text: String
    public var audioDuration: Double
    public var segments: Int
    /// The tail was recognized speculatively before release and reused.
    public var speculativeHit: Bool
    public var trace: TraceContext
}

/// Push-to-talk dictation: capture → incremental segment recognition → tail → post-processing.
/// The caller marks `hotkeyDown`/`hotkeyUp` and performs insertion (so the bench can run headless).
public actor DictationPipeline {
    public let engine: any ASREngine
    public let source: any AudioSource
    public var options: DictationOptions
    private let vad: any VoiceActivityDetector

    private var samples: [Float] = []
    /// Samples already handed to the recognizer.
    private var committed = 0
    private var silenceRun = 0
    private var speechSinceCommit = false
    /// Segment recognitions in audio order. They run concurrently (no queue), so the tail never waits for earlier segments.
    private var pending: [Task<Transcription, Error>] = []
    /// Speculative recognition of samples[committed..<end], valid while no new speech arrives after `end`.
    private var speculation: (start: Int, end: Int, task: Task<Transcription, Error>)?
    private var speechAfterSpeculation = false
    private var cutTimes: [Timestamp] = []
    /// Next sample index the VAD has not seen (frames are processed exactly once, in order).
    private var vadPosition = 0
    private var finished: [Int: Transcription] = [:]
    private var nextToEmit = 0
    private var segmentContinuation: AsyncStream<DictationEvent>.Continuation?
    /// Sample index at which the last partial pass was started.
    private var lastPartialAt = 0
    private var speculationGeneration = 0
    private var captureTask: Task<Void, Never>?
    private var trace = TraceContext()

    public init(engine: any ASREngine, source: any AudioSource, vad: any VoiceActivityDetector = EnergyVAD(),
                options: DictationOptions = DictationOptions()) {
        self.engine = engine
        self.source = source
        self.vad = vad
        self.options = options
    }

    public func setOptions(_ options: DictationOptions) {
        self.options = options
    }

    /// Starts a capture. The returned stream yields each finalized segment as soon as it (and all earlier ones)
    /// are recognized; it finishes after `end` has delivered the last segment.
    @discardableResult
    public func begin(trace: TraceContext) async throws -> AsyncStream<DictationEvent> {
        self.trace = trace
        samples.removeAll(keepingCapacity: true)
        samples.reserveCapacity(16_000 * 60)
        committed = 0
        silenceRun = 0
        speechSinceCommit = false
        pending.removeAll()
        speculation = nil
        speechAfterSpeculation = false
        cutTimes.removeAll()
        vadPosition = 0
        finished.removeAll()
        nextToEmit = 0
        segmentContinuation?.finish()
        lastPartialAt = 0
        let (segments, continuation) = AsyncStream<DictationEvent>.makeStream()
        segmentContinuation = continuation
        await vad.reset()
        let stream = try await source.startCapture()
        captureTask = Task { [weak self] in
            var first = true
            for await chunk in stream {
                guard let self else { return }
                try? await self.append(chunk, first: first)
                first = false
            }
        }
        return segments
    }

    /// Call on hotkey release. Returns once text is ready for insertion.
    public func end(trace incoming: TraceContext) async throws -> DictationResult {
        trace = trace.merging(incoming)
        await source.stopCapture()
        await captureTask?.value
        trace.mark(.lastAudioBuffer)

        var speculativeHit = false
        if let spec = speculation, spec.start == committed, !speechAfterSpeculation {
            // Nothing but silence since the speculative pass started: its result is the tail.
            adoptSpeculation()
            speculativeHit = true
        } else {
            speculation?.task.cancel()
            speculation = nil
        }
        // A tail with no speech since the last commit (e.g. silence after an adopted segment) is not worth a pass.
        let tailHasSpeech = speechSinceCommit || !options.incremental
        if speculativeHit || !tailHasSpeech {
            if !speculativeHit { speculativeHit = !pending.isEmpty }
            committed = samples.count
        }
        PerfRecorder.shared.record("dictation.speculative_hit", speculativeHit ? 1 : 0)
        if committed < samples.count { commit(upTo: samples.count) }
        var parts: [String] = []
        for task in pending { parts.append(try await task.value.text) }
        trace.mark(.asrTailDone)
        // Every segment is now finished; flush the ones not yet delivered and close the stream.
        for (index, task) in pending.enumerated() where finished[index] == nil {
            finished[index] = try await task.value
        }
        flushSegments()
        segmentContinuation?.finish()
        segmentContinuation = nil

        let raw = parts.filter { !$0.isEmpty }.joined(separator: " ")
        let text = postProcess(raw)
        trace.mark(.postProcessed)
        return DictationResult(rawText: raw, text: text, audioDuration: AudioFormat.duration(ofSamples: samples.count),
                               segments: pending.count, speculativeHit: speculativeHit, trace: trace)
    }

    private func postProcess(_ text: String) -> String {
        guard options.removeFillers else { return text }
        let remover = options.language == .ru ? FillerRemover.russian : FillerRemover.english
        return remover.apply(text, removeDiscourseFillers: options.removeDiscourseFillers)
    }

    /// Records a recognized segment and delivers every consecutive finished one, in order.
    private func segmentDone(_ index: Int, _ transcription: Transcription?) {
        guard index >= nextToEmit else { return }
        finished[index] = transcription ?? .empty()
        flushSegments()
    }

    private func flushSegments() {
        while let t = finished[nextToEmit] {
            let text = postProcess(t.text)
            if !text.isEmpty {
                segmentContinuation?.yield(.segment(DictationSegment(index: nextToEmit, text: text, cutAt: cutTimes[nextToEmit])))
            }
            nextToEmit += 1
        }
    }

    /// Appends a recognition to the ordered segment list and watches it for in-order delivery.
    private func enqueue(_ task: Task<Transcription, Error>) {
        let index = pending.count
        pending.append(task)
        cutTimes.append(.now())
        Task { [weak self] in
            let result = try? await task.value
            await self?.segmentDone(index, result)
        }
    }

    /// Called sequentially by the capture task (each call is awaited before the next chunk), so the
    /// suspension at the VAD call does not interleave frame processing.
    private func append(_ chunk: AudioChunk, first: Bool) async throws {
        if first { trace.mark(.firstAudioBuffer) }
        samples.append(contentsOf: chunk.samples)
        guard options.incremental else { return }

        let frame = vad.frameSize
        var position = vadPosition
        let minPause = Int(options.minPause * 16_000)
        let minSegment = Int(options.minSegment * 16_000)
        let speculativePause = Int(options.speculativePause * 16_000)
        while position + frame <= samples.count {
            let p = try await vad.speechProbability(Array(samples[position..<position + frame]))
            if p >= 0.5 {
                silenceRun = 0
                speechSinceCommit = true
                if speculation != nil { speechAfterSpeculation = true }
                // Long continuous speech: refresh the partial hypothesis (not adoptable while speech continues).
                if options.speculativeTail, position + frame - max(lastPartialAt, committed) >= Int(options.partialInterval * 16_000) {
                    speculate(upTo: position + frame)
                }
            } else {
                silenceRun += frame
                // Cut in the middle of the pause once it is long enough and the segment is worth sending.
                let cut = position + frame - silenceRun / 2
                if speechSinceCommit, silenceRun >= minPause, cut - committed >= minSegment {
                    if let spec = speculation, spec.start == committed, !speechAfterSpeculation, spec.end <= position + frame {
                        // The speculative pass already covers this segment (only silence followed): adopt it.
                        adoptSpeculation()
                    } else {
                        commit(upTo: cut)
                    }
                } else if options.speculativeTail, speechSinceCommit, silenceRun >= speculativePause,
                          speculation == nil || speechAfterSpeculation || speculation!.start != committed {
                    speculate(upTo: position + frame)
                }
            }
            position += frame
            vadPosition = position
        }
    }

    private func commit(upTo end: Int) {
        let segment = Array(samples[committed..<end])
        committed = end
        speechSinceCommit = false
        // A commit moves the tail start: any speculation over the old tail is obsolete.
        speculation?.task.cancel()
        speculation = nil
        speculationGeneration += 1
        segmentContinuation?.yield(.partial(""))
        enqueue(recognize(segment))
    }

    /// Turns the current speculation into a committed segment: the audio after `spec.end` was silence.
    private func adoptSpeculation() {
        guard let spec = speculation else { return }
        segmentContinuation?.yield(.partial(""))
        enqueue(spec.task)
        committed = spec.end
        speechSinceCommit = false
        speculation = nil
    }

    private func speculate(upTo end: Int) {
        speculation?.task.cancel()
        let task = recognize(Array(samples[committed..<end]))
        speculation = (committed, end, task)
        speechAfterSpeculation = false
        lastPartialAt = end
        speculationGeneration += 1
        let generation = speculationGeneration
        Task { [weak self] in
            guard let result = try? await task.value else { return }
            await self?.partialReady(generation, result.text)
        }
    }

    /// Shows a speculative/partial result unless a newer pass or a commit superseded it.
    private func partialReady(_ generation: Int, _ text: String) {
        guard generation == speculationGeneration, speculation != nil else { return }
        segmentContinuation?.yield(.partial(postProcess(text)))
    }

    private func recognize(_ segment: [Float]) -> Task<Transcription, Error> {
        let engine = engine
        let language = options.language
        return Task(priority: .userInitiated) {
            try await engine.transcribe(segment, language: language)
        }
    }
}

extension TraceContext {
    func merging(_ other: TraceContext) -> TraceContext {
        var merged = self
        for (stage, time) in other.marks { merged.mark(stage, at: time) }
        return merged
    }
}
