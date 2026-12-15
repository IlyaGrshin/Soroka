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
    /// This pass is a speculation over the whole open segment (the fallback partials when `streamingPartials` is off).
    public var partialInterval: Double = 1.0
    /// Live text for the open (not yet committed) segment every `partialHop` seconds while speech continues: the
    /// segment so far is re-decoded at low priority and split into a stable prefix (LocalAgreement-2: words two
    /// consecutive passes agree on) and a volatile tail. Segment commits, their text and the speculative tail are
    /// unchanged; a pass never starts once a pause reaches `speculativePause` or the key is released, and its result
    /// is dropped when a commit supersedes it. Off: partials come only from the `partialInterval` speculation.
    public var streamingPartials = true
    public var partialHop: Double = 0.32
    /// Partial passes are spaced so they take at most this share of wall time (long segments cost more per pass).
    public var partialMaxDuty: Double = 0.25
    /// Semantic end of utterance (needs a `TurnDetector` passed to the pipeline): once `turnCheckPause` of silence
    /// follows speech, the detector looks at the last ≤ 8 s of the current segment. P(complete) ≥ `turnThreshold`
    /// commits the segment right away (reusing the speculative result); otherwise the cut waits for
    /// `incompletePause` (≥ `minPause`) instead of `minPause`. Off: segments are cut only by `minPause`.
    public var turnDetection = false
    public var turnCheckPause: Double = 0.2
    public var turnThreshold: Float = 0.7
    public var incompletePause: Double = 0.35
    /// Text cue at the same check (`TurnTextRule`, Russian): the speculative hypothesis started at `speculativePause`
    /// is awaited and its ending read (. ? ! → complete; comma, conjunction, preposition, hesitation → incomplete).
    /// Fused with the detector by `TurnPolicy`; works without the detector too (text only). Off by default.
    public var turnTextCue = false
    /// Fused: the text says "complete" and the detector reaches this → commit now (below it: `minPause`).
    public var turnTextThreshold: Float = 0.7
    /// Fused: the text gives no clue → wait `incompletePause` (true) or `minPause` (false); never commits early.
    public var turnHoldOnNeutral = true
    /// Slow AGC on the VAD input only (`VADInputNormalizer`, as in calls): a quiet microphone is heard as speech, so a
    /// tail the VAD would call silence is not dropped. Recognition always gets the original audio.
    public var normalizeVADInput = true

    public init() {}

    /// Post-processing of recognized text (filler removal), as applied to every segment.
    public func postProcess(_ text: String) -> String {
        guard removeFillers else { return text }
        return FillerRemover.for(language).apply(text, removeDiscourseFillers: removeDiscourseFillers)
    }

    /// Discourse fillers removed by `postProcess` (live insertion holds them back while they are the last words).
    public var removedFillerPhrases: [String] {
        guard removeFillers, removeDiscourseFillers else { return [] }
        return FillerRemover.for(language).discourseFillers
    }
}

/// End-of-phrase decision at the turn check from the detector's P(complete) and the text cue (either may be absent).
public enum TurnPolicy {
    public struct Decision: Equatable, Sendable {
        /// Commit the segment now.
        public var commit: Bool
        /// Not now: wait `incompletePause` instead of `minPause`.
        public var hold: Bool

        public init(commit: Bool, hold: Bool) {
            self.commit = commit
            self.hold = hold
        }
    }

    /// - Text unfinished (comma, «и», «на», «ну»…): wait `incompletePause`, whatever the detector says.
    /// - Text finished (. ? !): commit now if P ≥ `turnTextThreshold`, otherwise the plain `minPause` (never the long
    ///   wait: GigaAM puts a period on most truncated phrases too, but a finished phrase scored low by the detector is
    ///   what made Smart Turn's P95 0.7 s).
    /// - Text without a clue: never early (such checks are mostly mid-phrase); `incompletePause` if
    ///   `turnHoldOnNeutral`, else `minPause`.
    /// - No text (speculation missing or text cue off): the detector alone (P ≥ `turnThreshold` → now, else wait).
    /// - No detector: the text alone (finished → now).
    public static func decide(probability: Float?, cue: TurnTextCue?, options: DictationOptions) -> Decision {
        if cue == .incomplete { return Decision(commit: false, hold: true) }
        switch (probability, cue) {
        case let (p?, nil): return Decision(commit: p >= options.turnThreshold, hold: p < options.turnThreshold)
        case let (p?, .complete?): return Decision(commit: p >= options.turnTextThreshold, hold: false)
        case (_?, _): return Decision(commit: false, hold: options.turnHoldOnNeutral)
        case (nil, let cue): return Decision(commit: cue == .complete, hold: false)
        }
    }
}

/// One end-of-phrase check (bench and developer tools): where, what each signal said, what was decided.
public struct TurnCheck: Sendable {
    /// Sample at the check; the open segment starts at `segmentStart` and becomes segment `segment` when committed.
    public var sample: Int
    public var segmentStart: Int
    public var segment: Int
    public var probability: Float?
    public var cue: TurnTextCue?
    /// Raw speculative hypothesis of the open segment (only with the text cue).
    public var text: String
    public var decision: TurnPolicy.Decision
    /// Length of the pause the check was in (s), filled when speech resumes or the key is released.
    public var pause: Double?
}

/// Finalized text, delivered while the key is still held so the app can insert it immediately.
/// Segments arrive strictly in audio order, already post-processed (fillers removed).
public struct DictationSegment: Sendable {
    public var index: Int
    public var text: String
    /// When the segment was cut (pause detected / key released) — start of its "cut → inserted" latency.
    public var cutAt: Timestamp
    /// When the last speech frame of the segment was processed (≈ end of speech) — start of "speech end → text".
    public var speechEndedAt: Timestamp
    /// Audio of the segment, in samples since `begin`.
    public var range: Range<Int>
    /// Cut by the key release (the tail), not by a pause.
    public var atRelease: Bool
    /// Committed early by the turn detector.
    public var turnCommit: Bool
}

/// Hypothesis for the not-yet-final tail: `stable` words are unlikely to change (two passes agreed on them),
/// `volatile` ones may still be revised. Both may change once the segment is final.
public struct DictationPartial: Sendable, Equatable {
    public var stable: String
    public var volatile: String
    /// Index of the open segment this hypothesis is for (its `DictationSegment.index` once committed).
    public var segment: Int
    /// Streaming partials: the newest hypothesis as raw recognizer words (before filler removal); the first `agreed`
    /// match the previous hypothesis (LocalAgreement-2) — the input of live insertion. Empty otherwise.
    public var words: [String]
    public var agreed: Int
    /// Per word of `words`: recognizer confidence and audio after it (empty when the engine reports no word times).
    public var evidence: WordEvidence

    public init(stable: String = "", volatile: String = "", segment: Int = 0, words: [String] = [], agreed: Int = 0,
                evidence: WordEvidence = WordEvidence()) {
        self.stable = stable
        self.volatile = volatile
        self.segment = segment
        self.words = words
        self.agreed = agreed
        self.evidence = evidence
    }

    public var text: String { stable.isEmpty ? volatile : volatile.isEmpty ? stable : stable + " " + volatile }
    public var isEmpty: Bool { stable.isEmpty && volatile.isEmpty }
}

/// Live dictation output while the key is held.
public enum DictationEvent: Sendable {
    /// Final text for a segment: insert into the field now. Delivered strictly in audio order.
    case segment(DictationSegment)
    /// Current hypothesis for the not-yet-final tail (may still change): show in a HUD, never insert.
    /// An empty partial clears the HUD (the tail became final or there is nothing pending).
    case partial(DictationPartial)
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
    /// Smart Turn; attached when its model is ready (`setTurnDetector`), so dictation never waits for it.
    private var turnDetector: (any TurnDetector)?

    /// Audio of the current/last session; kept allocated across sessions (`begin` empties it).
    private var samples: [Float] = []
    /// Per-dictation state: `begin` starts a fresh one. Counters that must never repeat across sessions
    /// (`speculationGeneration`, `liveEpoch`) live outside it.
    private struct Session {
        /// Samples already handed to the recognizer.
        var committed = 0
        var silenceRun = 0
        var speechSinceCommit = false
        /// Segment recognitions in audio order. They run concurrently (no queue), so the tail never waits for earlier
        /// segments.
        var pending: [Task<Transcription, Error>] = []
        /// Speculative recognition of samples[committed..<end], valid while no new speech arrives after `end`.
        var speculation: (start: Int, end: Int, task: Task<Transcription, Error>, pass: Int32)?
        var speechAfterSpeculation = false
        var cutInfo: [(cutAt: Timestamp, speechEndedAt: Timestamp, range: Range<Int>, atRelease: Bool, turn: Bool)] = []
        /// Processing time of the most recent speech frame.
        var lastSpeechAt = Timestamp.now()
        /// The turn detector already ran in the current pause; `turnIncomplete` = it said "not finished".
        var turnChecked = false
        var turnIncomplete = false
        /// Every end-of-phrase check of the session (a few per dictation).
        var turnChecks: [TurnCheck] = []
        var releasing = false
        /// Next sample index the VAD has not seen (frames are processed exactly once, in order).
        var vadPosition = 0
        var vadNormalizer = VADInputNormalizer()
        var finished: [Int: Transcription] = [:]
        var nextToEmit = 0
        /// Sample index at which the last partial pass was started.
        var lastPartialAt = 0
        /// Developer timeline (Debug): VAD state as last reported, so only transitions are recorded.
        var devInSpeech = false
    }
    private var session = Session()
    /// Every end-of-phrase check of the current session (a few per dictation).
    public var turnChecks: [TurnCheck] { session.turnChecks }
    private var segmentContinuation: AsyncStream<DictationEvent>.Continuation?
    private var speculationGeneration = 0
    /// Streaming partials: the pass in flight, the sample it decodes up to, the earliest time the next may start,
    /// and LocalAgreement state for the open segment (reset at every commit; `liveEpoch` drops stale results).
    private var livePass: Task<Void, Never>?
    private var liveEnd = 0
    private var liveDoneAt = Timestamp.now()
    private var liveCooldownMs = 0.0
    private var liveEpoch = 0
    private var livePrevious: [String] = []
    private var captureTask: Task<Void, Never>?
    private var trace = TraceContext()

    public init(engine: any ASREngine, source: any AudioSource, vad: any VoiceActivityDetector = EnergyVAD(),
                turnDetector: (any TurnDetector)? = nil, options: DictationOptions = DictationOptions()) {
        self.engine = engine
        self.source = source
        self.vad = vad
        self.turnDetector = turnDetector
        self.options = options
    }

    public func setOptions(_ options: DictationOptions) {
        self.options = options
    }

    /// Attaches (or removes) the end-of-phrase detector; used from the next audio chunk on.
    public func setTurnDetector(_ detector: (any TurnDetector)?) {
        turnDetector = detector
    }

    public var hasTurnDetector: Bool { turnDetector != nil }

    /// Starts a capture. The returned stream yields each finalized segment as soon as it (and all earlier ones)
    /// are recognized; it finishes after `end` has delivered the last segment.
    @discardableResult
    public func begin(trace: TraceContext) async throws -> AsyncStream<DictationEvent> {
        self.trace = trace
        samples.removeAll(keepingCapacity: true)
        samples.reserveCapacity(16_000 * 60)
        session = Session()
        segmentContinuation?.finish()
        resetLive()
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
        // The segment stream always finishes, also when a segment's recognition throws: its consumer (the app's
        // insertion task) must not wait forever, nor wake up in the next dictation.
        defer {
            segmentContinuation?.finish()
            segmentContinuation = nil
        }
        trace = trace.merging(incoming)
        await source.stopCapture()
        await captureTask?.value
        trace.mark(.lastAudioBuffer)
        DevProbe.mark(.captureStopped, a: samples.count)
        session.releasing = true
        resetLive()
        closeTurnCheck()

        var speculativeHit = false
        if let spec = session.speculation, spec.start == session.committed, !session.speechAfterSpeculation {
            // Nothing but silence since the speculative pass started: its result is the tail.
            adoptSpeculation()
            speculativeHit = true
        } else {
            session.speculation?.task.cancel()
            session.speculation = nil
        }
        // A tail with no speech since the last commit (e.g. silence after an adopted segment) is not worth a pass.
        let tailHasSpeech = session.speechSinceCommit || !options.incremental
        if speculativeHit || !tailHasSpeech {
            if !speculativeHit { speculativeHit = !session.pending.isEmpty }
            session.committed = samples.count
        }
        PerfRecorder.shared.record("dictation.speculative_hit", speculativeHit ? 1 : 0)
        if session.committed < samples.count { commit(upTo: samples.count) }
        var results: [Transcription] = []
        for task in session.pending { results.append(try await task.value) }
        trace.mark(.asrTailDone)
        // Every segment is now finished; flush the ones not yet delivered and close the stream.
        for (index, result) in results.enumerated() where session.finished[index] == nil { session.finished[index] = result }
        flushSegments()
        segmentContinuation?.finish()

        let raw = results.map(\.text).filter { !$0.isEmpty }.joined(separator: " ")
        let text = postProcess(raw)
        trace.mark(.postProcessed)
        DevProbe.mark(.postProcessed)
        return DictationResult(rawText: raw, text: text, audioDuration: AudioFormat.duration(ofSamples: samples.count),
                               segments: session.pending.count, speculativeHit: speculativeHit, trace: trace)
    }

    private func postProcess(_ text: String) -> String { options.postProcess(text) }

    /// Records a recognized segment and delivers every consecutive finished one, in order.
    private func segmentDone(_ index: Int, _ transcription: Transcription?) {
        guard index >= session.nextToEmit else { return }
        session.finished[index] = transcription ?? .empty()
        flushSegments()
    }

    private func flushSegments() {
        while let t = session.finished[session.nextToEmit] {
            let text = postProcess(t.text)
            if !text.isEmpty {
                let info = session.cutInfo[session.nextToEmit]
                segmentContinuation?.yield(.segment(DictationSegment(index: session.nextToEmit, text: text, cutAt: info.cutAt,
                                                                     speechEndedAt: info.speechEndedAt, range: info.range,
                                                                     atRelease: info.atRelease, turnCommit: info.turn)))
            }
            session.nextToEmit += 1
        }
    }

    /// Appends a recognition to the ordered segment list and watches it for in-order delivery.
    private func enqueue(_ task: Task<Transcription, Error>, range: Range<Int>, turn: Bool, pass: Int32) {
        let index = session.pending.count
        session.pending.append(task)
        session.cutInfo.append((.now(), session.lastSpeechAt, range, session.releasing, turn))
        DevProbe.mark(.segmentCut, ticks2: session.lastSpeechAt.ticks, a: index, b: Int(pass),
                      c: (session.releasing ? 1 : 0) | (turn ? 2 : 0), value: Double(range.lowerBound), value2: Double(range.upperBound))
        Task { [weak self] in
            let result = try? await task.value
            await self?.segmentDone(index, result)
        }
    }

    /// Called sequentially by the capture task (each call is awaited before the next chunk), so the
    /// suspension at the VAD call does not interleave frame processing.
    private func append(_ chunk: AudioChunk, first: Bool) async throws {
        if first {
            trace.mark(.firstAudioBuffer)
            DevProbe.mark(.firstChunk)
        }
        samples.append(contentsOf: chunk.samples)
        DevProbe.audioArrived(endSample: samples.count)
        guard options.incremental else { return }

        let frame = vad.frameSize
        var position = session.vadPosition
        let minPause = Int(options.minPause * 16_000)
        let minSegment = Int(options.minSegment * 16_000)
        let speculativePause = Int(options.speculativePause * 16_000)
        let useDetector = options.turnDetection && turnDetector != nil
        let useText = options.turnTextCue && options.speculativeTail
        let useTurn = useDetector || useText
        let turnCheckPause = Int(options.turnCheckPause * 16_000)
        let incompletePause = Int(options.incompletePause * 16_000)
        while position + frame <= samples.count {
            var window = Array(samples[position..<position + frame])
            if options.normalizeVADInput { window = session.vadNormalizer.process(window) }
            let p = try await vad.speechProbability(window)
            if p >= 0.5 {
                if !session.devInSpeech, DevProbe.isRecording {
                    session.devInSpeech = true
                    DevProbe.mark(.speechStart, a: position)
                }
                if session.silenceRun > 0 { closeTurnCheck() }
                session.silenceRun = 0
                session.speechSinceCommit = true
                session.lastSpeechAt = .now()
                session.turnChecked = false
                session.turnIncomplete = false
                if session.speculation != nil { session.speechAfterSpeculation = true }
                // Long continuous speech: refresh the partial hypothesis (not adoptable while speech continues).
                if options.speculativeTail, position + frame - max(session.lastPartialAt, session.committed) >= Int(options.partialInterval * 16_000) {
                    speculate(upTo: position + frame)
                }
            } else {
                session.silenceRun += frame
                if session.devInSpeech, session.silenceRun >= speculativePause {
                    session.devInSpeech = false
                    DevProbe.mark(.speechEnd, a: position + frame - session.silenceRun)
                }
                // Cut in the middle of the pause once it is long enough and the segment is worth sending.
                let cut = position + frame - session.silenceRun / 2
                var turnCommit = false
                if useTurn, session.speechSinceCommit, !session.turnChecked, session.silenceRun >= turnCheckPause,
                   cut - session.committed >= minSegment {
                    session.turnChecked = true
                    var probability: Float?
                    if useDetector, let turnDetector {
                        let start = Timestamp.now()
                        let window = Array(samples[max(session.committed, position + frame - SmartTurnDetector.windowSamples)..<(position + frame)])
                        let p = (try? await turnDetector.completionProbability(window)) ?? 0
                        probability = p
                        PerfRecorder.shared.record("dictation.turn_ms", start.milliseconds(to: .now()))
                        DevProbe.mark(.turnCheck, value: start.milliseconds(to: .now()), value2: Double(p))
                    }
                    // Text cue: the speculative pass over this very segment (started at `speculativePause`) is the
                    // segment's text if it is committed now, so waiting for it costs the commit nothing.
                    var cue: TurnTextCue?
                    var text = ""
                    if useText, let spec = session.speculation, spec.start == session.committed, !session.speechAfterSpeculation {
                        let start = Timestamp.now()
                        if let result = try? await spec.task.value {
                            text = result.text
                            cue = TurnTextRule.cue(text, russian: options.language == .ru)
                        }
                        PerfRecorder.shared.record("dictation.turn_text_wait_ms", start.milliseconds(to: .now()))
                    }
                    let decision = TurnPolicy.decide(probability: probability, cue: cue, options: options)
                    turnCommit = decision.commit
                    session.turnIncomplete = decision.hold
                    session.turnChecks.append(TurnCheck(sample: position + frame, segmentStart: session.committed,
                                                        segment: session.pending.count, probability: probability, cue: cue,
                                                        text: text, decision: decision))
                    PerfRecorder.shared.record("dictation.turn_commit", turnCommit ? 1 : 0)
                }
                let pause = useTurn && session.turnIncomplete ? max(minPause, incompletePause) : minPause
                if session.speechSinceCommit, turnCommit || session.silenceRun >= pause, cut - session.committed >= minSegment {
                    if let spec = session.speculation, spec.start == session.committed, !session.speechAfterSpeculation,
                       spec.end <= position + frame {
                        // The speculative pass already covers this segment (only silence followed): adopt it.
                        adoptSpeculation(turn: turnCommit)
                    } else {
                        commit(upTo: cut, turn: turnCommit)
                    }
                } else if options.speculativeTail, session.speechSinceCommit, session.silenceRun >= speculativePause,
                          session.speculation == nil || session.speechAfterSpeculation || session.speculation!.start != session.committed {
                    speculate(upTo: position + frame)
                }
            }
            position += frame
            session.vadPosition = position
        }
        maybeStartLivePass()
    }

    /// The pause of the last turn check ended (speech resumed or the key was released): record its length.
    private func closeTurnCheck() {
        guard let last = session.turnChecks.indices.last, session.turnChecks[last].pause == nil else { return }
        session.turnChecks[last].pause = Double(session.silenceRun) / 16_000
    }

    private func commit(upTo end: Int, turn: Bool = false) {
        let segment = Array(samples[session.committed..<end])
        let range = session.committed..<end
        session.committed = end
        session.speechSinceCommit = false
        // A commit moves the tail start: any speculation over the old tail is obsolete.
        session.speculation?.task.cancel()
        session.speculation = nil
        speculationGeneration += 1
        resetLive()
        segmentContinuation?.yield(.partial(DictationPartial(segment: session.pending.count + 1)))
        let pass = DevProbe.nextPass()
        enqueue(recognize(segment, pass: pass), range: range, turn: turn, pass: pass)
    }

    /// Turns the current speculation into a committed segment: the audio after `spec.end` was silence.
    private func adoptSpeculation(turn: Bool = false) {
        guard let spec = session.speculation else { return }
        resetLive()
        segmentContinuation?.yield(.partial(DictationPartial(segment: session.pending.count + 1)))
        enqueue(spec.task, range: spec.start..<spec.end, turn: turn, pass: spec.pass)
        session.committed = spec.end
        session.speechSinceCommit = false
        session.speculation = nil
    }

    private func speculate(upTo end: Int) {
        session.speculation?.task.cancel()
        let pass = DevProbe.nextPass()
        let task = recognize(Array(samples[session.committed..<end]), pass: pass, kind: 1)
        session.speculation = (session.committed, end, task, pass)
        session.speechAfterSpeculation = false
        session.lastPartialAt = end
        speculationGeneration += 1
        let generation = speculationGeneration
        let start = Timestamp.now()
        Task { [weak self] in
            guard let result = try? await task.value else { return }
            PerfRecorder.shared.record("dictation.speculation_ms", start.milliseconds(to: .now()))
            await self?.partialReady(generation, result)
        }
    }

    /// Shows a speculative/partial result unless a newer pass or a commit superseded it.
    private func partialReady(_ generation: Int, _ result: Transcription) {
        guard generation == speculationGeneration, session.speculation != nil else { return }
        if options.streamingPartials {
            // The speculation decodes the same open segment: one more hypothesis for the live text.
            liveReady(liveEpoch, result)
        } else {
            segmentContinuation?.yield(.partial(DictationPartial(stable: postProcess(result.text), segment: session.pending.count)))
        }
    }

    // MARK: - Streaming partials

    private func resetLive() {
        livePass?.cancel()
        livePass = nil
        liveEpoch += 1
        livePrevious = []
        liveEnd = session.committed
        liveCooldownMs = 0
    }

    /// Starts a low-priority pass over the open segment once `partialHop` of new audio arrived during speech.
    /// Never while a pause is long enough for the speculative tail (that pass is the better hypothesis and the
    /// segment cut follows), never after release, never two at once.
    private func maybeStartLivePass() {
        guard options.streamingPartials, options.incremental, !session.releasing, livePass == nil, session.speechSinceCommit,
              session.silenceRun < Int(options.speculativePause * 16_000) else { return }
        let end = samples.count
        guard end - max(liveEnd, session.committed) >= Int(options.partialHop * 16_000),
              liveDoneAt.milliseconds(to: .now()) >= liveCooldownMs else { return }
        liveEnd = end
        let audio = Array(samples[session.committed..<end])
        let engine = engine, language = options.language, epoch = liveEpoch
        let duty = max(0.05, options.partialMaxDuty)
        let pass = DevProbe.nextPass()
        livePass = Task(priority: .utility) { [weak self] in
            let start = Timestamp.now()
            DevProbe.mark(.asrStart, at: start, a: Int(pass), b: 2, c: audio.count)
            let result = try? await DevProbe.withPass(pass) { try await engine.transcribe(audio, language: language) }
            DevProbe.mark(.asrEnd, a: Int(pass), b: result == nil || Task.isCancelled ? 1 : 0)
            let ms = start.milliseconds(to: .now())
            PerfRecorder.shared.record("dictation.partial_ms", ms)
            await self?.livePassDone(epoch, result, computeMs: ms, duty: duty)
        }
    }

    private func livePassDone(_ epoch: Int, _ result: Transcription?, computeMs: Double, duty: Double) {
        guard epoch == liveEpoch else { return }
        livePass = nil
        liveDoneAt = .now()
        liveCooldownMs = computeMs * (1 / duty - 1)
        if let result { liveReady(epoch, result) }
    }

    /// LocalAgreement-2 over word sequences: the prefix the newest hypothesis shares with the previous one is stable,
    /// the rest volatile. The newest hypothesis is always shown whole (stable words are not frozen: a word the model
    /// revises with more context is corrected at once, not only when the segment is inserted).
    private func liveReady(_ epoch: Int, _ result: Transcription) {
        guard epoch == liveEpoch, !session.releasing else { return }
        let words = result.text.split(whereSeparator: \.isWhitespace).map(String.init)
        var agreed = 0
        while agreed < words.count, agreed < livePrevious.count, WordKey.make(words[agreed]) == WordKey.make(livePrevious[agreed]) {
            agreed += 1
        }
        livePrevious = words
        let partial = DictationPartial(stable: postProcess(words[..<agreed].joined(separator: " ")),
                                       volatile: postProcess(words[agreed...].joined(separator: " ")),
                                       segment: session.pending.count, words: words, agreed: agreed,
                                       evidence: Self.evidence(result, words: words))
        guard !partial.isEmpty else { return }
        segmentContinuation?.yield(.partial(partial))
    }

    /// Per-word confidence and right context of a hypothesis, when the engine reported every word of `words`.
    static func evidence(_ result: Transcription, words: [String]) -> WordEvidence {
        guard result.words.count == words.count, result.words.allSatisfy({ $0.confidence != nil }) else { return WordEvidence() }
        return WordEvidence(confidence: result.words.map { $0.confidence ?? 0 },
                            rightContext: result.words.map { result.audioDuration - $0.end })
    }

    /// `kind` (developer timeline): 0 segment, 1 speculation.
    private func recognize(_ segment: [Float], pass: Int32, kind: Int = 0) -> Task<Transcription, Error> {
        let engine = engine
        let language = options.language
        return Task(priority: .userInitiated) {
            DevProbe.mark(.asrStart, a: Int(pass), b: kind, c: segment.count)
            do {
                let result = try await DevProbe.withPass(pass) { try await engine.transcribe(segment, language: language) }
                DevProbe.mark(.asrEnd, a: Int(pass))
                return result
            } catch {
                DevProbe.mark(.asrEnd, a: Int(pass), b: 1)
                throw error
            }
        }
    }

    /// The audio captured in the current/last session (16 kHz mono). Developer tools only (copies the buffer).
    public func recordedAudio() -> [Float] { samples }
}

extension TraceContext {
    func merging(_ other: TraceContext) -> TraceContext {
        var merged = self
        for (stage, time) in other.marks { merged.mark(stage, at: time) }
        return merged
    }
}
