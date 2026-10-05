import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

/// Live captions for one channel via Parakeet Unified buffered streaming (EN, 160 ms hops, 560 ms lookahead).
/// Emits the growing caption text; the caller shows the tail of it in the captions panel.
public actor LiveCaptions {
    let engine: ParakeetEngine
    let latency: ParakeetEngine.StreamingLatency

    public init(engine: ParakeetEngine, latency: ParakeetEngine.StreamingLatency = .ms560) {
        self.engine = engine
        self.latency = latency
    }

    /// Consumes audio until the source finishes. `onText` receives each newly finalized piece of text.
    public func run(_ chunks: AsyncStream<AudioChunk>, onText: @Sendable (String) async -> Void) async throws {
        try await engine.prepareStreaming(latency)
        let stream = try await engine.makeStream(latency)
        for await chunk in chunks {
            let received = Timestamp.now()
            let piece = try await stream.feed(chunk.samples)
            if !piece.isEmpty {
                PerfRecorder.shared.record("live.chunk_to_caption_ms", received.milliseconds(to: .now()))
                await onText(piece)
            }
        }
        let tail = try await stream.finish()
        if !tail.isEmpty { await onText(tail) }
    }
}
