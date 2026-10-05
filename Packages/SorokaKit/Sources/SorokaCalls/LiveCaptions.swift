import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

/// Live captions for one channel:
/// - EN: Parakeet Unified buffered streaming (160 ms hops, 560 ms lookahead) — finalized text only;
/// - RU: GigaAM e2e_rnnt buffered streaming (`GigaAMRNNTEngine.Stream`) — committed text + a volatile tail.
/// The caller shows the tail of the caption text in the captions panel.
public actor LiveCaptions {
    public enum Source: Sendable {
        case parakeet(ParakeetEngine, ParakeetEngine.StreamingLatency)
        case gigaAM(GigaAMRNNTEngine, hop: Double, vad: any VoiceActivityDetector)
    }

    /// `committed`: new text to append (starts with a space between words); `volatile`: current unstable tail;
    /// `words`: the committed words with stream-relative times (RU captions; empty for EN), for speaker attribution.
    public struct Update: Sendable {
        public var committed: String
        public var volatile: String
        public var words: [StreamWord] = []
    }

    let source: Source

    public init(engine: ParakeetEngine, latency: ParakeetEngine.StreamingLatency = .ms560) {
        source = .parakeet(engine, latency)
    }

    public init(engine: GigaAMRNNTEngine, hop: Double = 0.32, vad: any VoiceActivityDetector = EnergyVAD()) {
        source = .gigaAM(engine, hop: hop, vad: vad)
    }

    /// Consumes audio until the source finishes. `onUpdate` receives newly committed text and the volatile tail.
    public func run(_ chunks: AsyncStream<AudioChunk>, onUpdate: @Sendable (Update) async -> Void) async throws {
        switch source {
        case .parakeet(let engine, let latency):
            try await engine.prepareStreaming(latency)
            let stream = try await engine.makeStream(latency)
            for await chunk in chunks {
                let received = Timestamp.now()
                let piece = try await stream.feed(chunk.samples)
                if !piece.isEmpty {
                    PerfRecorder.shared.record("live.chunk_to_caption_ms", received.milliseconds(to: .now()))
                    await onUpdate(Update(committed: piece, volatile: ""))
                }
            }
            let tail = try await stream.finish()
            if !tail.isEmpty { await onUpdate(Update(committed: tail, volatile: "")) }
        case .gigaAM(let engine, let hop, let vad):
            await vad.reset()
            let stream = engine.makeStream(hop: hop, vad: vad)
            var shownTail = ""
            func text(_ words: [StreamWord]) -> String { words.map { " " + $0.text }.joined() }
            for await chunk in chunks {
                let received = Timestamp.now()
                let update = try await stream.push(chunk.samples)
                let tail = text(update.volatile)
                guard !update.committed.isEmpty || tail != shownTail else { continue }
                if !update.committed.isEmpty {
                    PerfRecorder.shared.record("live.chunk_to_caption_ms", received.milliseconds(to: .now()))
                }
                shownTail = tail
                await onUpdate(Update(committed: text(update.committed), volatile: tail, words: update.committed))
            }
            let last = try await stream.finish()
            await onUpdate(Update(committed: text(last.committed), volatile: "", words: last.committed))
        }
    }
}
