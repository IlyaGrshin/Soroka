import Foundation
import Testing
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaPipelines

/// Returns "s<seconds>" per segment; the first segment is the slowest, so completion order is reversed.
final class FakeEngine: ASREngine, @unchecked Sendable {
    let descriptor = EngineDescriptor(id: "fake", languages: [.ru], backend: .system, quantization: "none",
                                      sizeBytes: 0, streaming: false)
    private var calls = 0
    private let lock = NSLock()

    func prepare() async throws {}

    func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        let call = lock.withLock { calls += 1; return calls }
        try await Task.sleep(for: .milliseconds(call == 1 ? 150 : 10))
        let speech = samples.filter { abs($0) > 0.05 }.count
        let seconds = Int((Double(speech) / 16_000).rounded())
        return Transcription(text: seconds > 0 ? "Фраза \(seconds)." : "", audioDuration: Double(samples.count) / 16_000)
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
        let pipeline = DictationPipeline(engine: FakeEngine(), source: FileAudioSource(samples: audio, speed: 20),
                                         options: options)
        var trace = TraceContext()
        trace.mark(.hotkeyDown)
        let stream = try await pipeline.begin(trace: trace)
        let collector = Task { () -> [DictationSegment] in
            var got: [DictationSegment] = []
            for await event in stream { if case .segment(let s) = event { got.append(s) } }
            return got
        }
        try await Task.sleep(for: .seconds(Double(audio.count) / 16_000 / 20 + 0.5))
        let result = try await pipeline.end(trace: TraceContext())
        let segments = await collector.value
        let texts = segments.map { $0.text }
        let indices = segments.map { $0.index }
        #expect(texts == ["Фраза 1.", "Фраза 2.", "Фраза 3."])
        #expect(indices == indices.sorted())
        #expect(result.text == "Фраза 1. Фраза 2. Фраза 3.")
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
        // Streaming: passes every 0.32 s of audio, spaced by the fake engine's compute (150 ms first call).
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
