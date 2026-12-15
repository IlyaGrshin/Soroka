import Foundation
import Testing
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaPipelines
import Synchronization

/// Returns "s<seconds>" per segment; the first segment is the slowest, so completion order is reversed.
final class FakeEngine: ASREngine, Sendable {
    let descriptor = EngineDescriptor(id: "fake", languages: [.ru], backend: .system, quantization: "none",
                                      sizeBytes: 0, streaming: false)
    private let calls = Mutex(0)

    func prepare() async throws {}

    func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        let call = calls.withLock { calls in
            calls += 1
            return calls
        }
        try await Task.sleep(for: .milliseconds(call == 1 ? 150 : 10))
        let speech = samples.filter { abs($0) > 0.05 }.count
        let seconds = Int((Double(speech) / 16_000).rounded())
        return Transcription(text: seconds > 0 ? "Фраза \(seconds)." : "", audioDuration: Double(samples.count) / 16_000)
    }
}

/// Every recognition fails (a model error mid-dictation).
final class FailingEngine: ASREngine, Sendable {
    struct Failure: Error {}
    let descriptor = EngineDescriptor(id: "failing", languages: [.ru], backend: .system, quantization: "none",
                                      sizeBytes: 0, streaming: false)
    func prepare() async throws {}
    func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription { throw Failure() }
}

/// Test-controlled microphone: the whole recording is in the stream as soon as the capture starts (no wall-clock
/// pacing); the stream ends at `stopCapture`, i.e. the key release. Segments are still cut while the key is "held",
/// because the pipeline processes the buffered chunks before `end` stops the capture.
final class ScriptedAudioSource: AudioSource, Sendable {
    let samples: [Float]
    private let continuation = Mutex<AsyncStream<AudioChunk>.Continuation?>(nil)

    init(samples: [Float]) { self.samples = samples }

    func startCapture() async throws -> AsyncStream<AudioChunk> {
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        let chunk = 10 * AudioFormat.samplesPerMillisecond
        var position = 0
        while position < samples.count {
            let end = min(position + chunk, samples.count)
            continuation.yield(AudioChunk(samples: Array(samples[position..<end]), startSample: position))
            position = end
        }
        self.continuation.withLock { $0 = continuation }
        return stream
    }

    func stopCapture() async {
        continuation.withLock {
            $0?.finish()
            $0 = nil
        }
    }
}

@Suite struct PipelineTests {
    /// 1 s, 2 s, 3 s tone bursts separated by 0.8 s of near-silence.
    static func audio() -> [Float] {
        var out = [Float](repeating: 0.001, count: 8_000)
        for seconds in 1...3 {
            out += (0..<(seconds * 16_000)).map { Float(sin(Double($0) * 0.3)) * 0.3 }
            out += [Float](repeating: 0.001, count: 12_800)
        }
        return out
    }

    @Test func segmentsArriveInOrderWhileHeld() async throws {
        let audio = Self.audio()
        var options = DictationOptions()
        options.minSegment = 0.5
        options.removeFillers = false
        let pipeline = DictationPipeline(engine: FakeEngine(), source: ScriptedAudioSource(samples: audio), options: options)
        var trace = TraceContext()
        trace.mark(.hotkeyDown)
        let stream = try await pipeline.begin(trace: trace)
        let collector = Task { () -> [DictationSegment] in
            var got: [DictationSegment] = []
            for await event in stream { if case .segment(let s) = event { got.append(s) } }
            return got
        }
        let result = try await pipeline.end(trace: TraceContext())
        let segments = await collector.value
        let texts = segments.map { $0.text }
        let indices = segments.map { $0.index }
        #expect(texts == ["Фраза 1.", "Фраза 2.", "Фраза 3."])
        #expect(indices == indices.sorted())
        #expect(segments.filter { !$0.atRelease }.count >= 2) // cut at pauses, not only at the release
        #expect(result.text == "Фраза 1. Фраза 2. Фраза 3.")
    }

    /// A failing recognition makes `end` throw, and the segment stream still finishes (the app's insertion task
    /// waits on it), also for the next dictation on the same pipeline.
    @Test(.timeLimit(.minutes(1))) func failedEndFinishesTheSegmentStream() async throws {
        var options = DictationOptions()
        options.minSegment = 0.5
        let pipeline = DictationPipeline(engine: FailingEngine(), source: ScriptedAudioSource(samples: Self.audio()),
                                         options: options)
        for _ in 0..<2 {
            let stream = try await pipeline.begin(trace: TraceContext())
            let collector = Task { () -> Int in
                var segments = 0
                for await event in stream { if case .segment = event { segments += 1 } }
                return segments
            }
            await #expect(throws: FailingEngine.Failure.self) { try await pipeline.end(trace: TraceContext()) }
            #expect(await collector.value == 0)
        }
    }

    /// Hears only frames above a fixed level, as Silero barely fires on speech far below normal level.
    struct FixedLevelVAD: VoiceActivityDetector {
        let frameSize = 512
        func speechProbability(_ frame: [Float]) async throws -> Float {
            (frame.map { $0 * $0 }.reduce(0, +) / Float(frame.count)).squareRoot() > 0.02 ? 1 : 0
        }
        func reset() async {}
    }

    /// Says whether the segment it got holds the quiet tone.
    final class QuietToneEngine: ASREngine, Sendable {
        let descriptor = EngineDescriptor(id: "quiet", languages: [.ru], backend: .system, quantization: "none",
                                          sizeBytes: 0, streaming: false)
        func prepare() async throws {}
        func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
            Transcription(text: samples.contains { abs($0) > 0.005 } ? "Тихо." : "", audioDuration: Double(samples.count) / 16_000)
        }
    }

    /// A quiet microphone (speech at about −43 dBFS): without the VAD input AGC the VAD hears no speech and the tail
    /// is not recognized at all; with it the phrase is kept. Recognition gets the original (quiet) audio either way.
    @Test(arguments: [false, true]) func quietSpeechIsKeptWithVADInputNormalization(normalize: Bool) async throws {
        var audio = [Float](repeating: 0.0001, count: 8_000)
        audio += (0..<32_000).map { Float(sin(Double($0) * 0.3)) * 0.01 }
        audio += [Float](repeating: 0.0001, count: 8_000)
        var options = DictationOptions()
        options.normalizeVADInput = normalize
        options.removeFillers = false
        let pipeline = DictationPipeline(engine: QuietToneEngine(), source: ScriptedAudioSource(samples: audio),
                                         vad: FixedLevelVAD(), options: options)
        let stream = try await pipeline.begin(trace: TraceContext())
        let drain = Task { for await _ in stream {} }
        let result = try await pipeline.end(trace: TraceContext())
        await drain.value
        #expect(result.text == (normalize ? "Тихо." : ""))
    }
}

@Suite struct PartialEventTests {
    @Test(arguments: [false, true]) func longSpeechProducesPartialsThenFinalSegment(streaming: Bool) async throws {
        // 3.5 s of continuous "speech", then 0.8 s of silence.
        var audio = [Float](repeating: 0.001, count: 8_000)
        audio += (0..<56_000).map { Float(sin(Double($0) * 0.3)) * 0.3 }
        audio += [Float](repeating: 0.001, count: 12_800)
        var options = DictationOptions()
        options.removeFillers = false
        options.minSegment = 0.5
        options.streamingPartials = streaming
        // Streaming: passes every 0.32 s of audio, spaced by the fake engine's compute (150 ms first call). Paced in
        // wall time on purpose: live passes are spaced by measured compute time (`partialMaxDuty`), so a recording
        // delivered all at once would yield a single pass.
        let speed: Double = streaming ? 2 : 10
        let pipeline = DictationPipeline(engine: FakeEngine(), source: FileAudioSource(samples: audio, speed: speed),
                                         options: options)
        let stream = try await pipeline.begin(trace: TraceContext())
        let collector = Task { () -> [DictationEvent] in
            var got: [DictationEvent] = []
            for await event in stream { got.append(event) }
            return got
        }
        try await Task.sleep(for: .seconds(Double(audio.count) / 16_000 / speed + 0.6))
        _ = try await pipeline.end(trace: TraceContext())
        let events = await collector.value
        let partials = events.compactMap { if case .partial(let p) = $0, !p.isEmpty { return p } else { return nil } }
        let segments = events.compactMap { if case .segment(let s) = $0 { return s.text } else { return nil } }
        #expect(!partials.isEmpty)
        #expect(segments == ["Фраза 3."] || segments == ["Фраза 4."])
        if streaming {
            // Hops every 0.32 s of audio: several passes; "Фраза" agrees across passes and becomes stable.
            #expect(partials.count >= 3)
            #expect(partials.contains { $0.stable.hasPrefix("Фраза") && !$0.volatile.isEmpty })
        } else {
            #expect(partials.allSatisfy { $0.volatile.isEmpty })
        }
        // The HUD is cleared before (or when) the final segment arrives.
        if let lastPartial = events.lastIndex(where: { if case .partial = $0 { return true } else { return false } }),
           let firstSegment = events.firstIndex(where: { if case .segment = $0 { return true } else { return false } }) {
            if case .partial(let p) = events[lastPartial], lastPartial > firstSegment { #expect(p.isEmpty) }
        }
    }
}
