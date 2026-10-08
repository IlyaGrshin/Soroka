import CoreAI
import Foundation
import SorokaAudio

/// Silero VAD v6 (MIT) via Core AI, explicit-state asset from `Tools/convert/silero_vad`.
/// 512-sample windows (32 ms) with a 64-sample context; CPU-only (~66 µs/window, ANE/GPU are ~10× slower).
@available(macOS 27, *)
public actor SileroVAD: VoiceActivityDetector {
    public nonisolated let frameSize = 512
    private let runner: CoreAIRunner
    private var context = [Float](repeating: 0, count: 64)
    private var state = NDArray(scalars: [Float](repeating: 0, count: 256), shape: [2, 1, 128])

    public init(modelURL: URL) async throws {
        runner = try await CoreAIRunner(url: modelURL, computeUnit: .cpu)
    }

    public func reset() async {
        context = [Float](repeating: 0, count: 64)
        state = NDArray(scalars: [Float](repeating: 0, count: 256), shape: [2, 1, 128])
    }

    public func speechProbability(_ frame: [Float]) async throws -> Float {
        let input = NDArray.copying(context + frame, shape: [1, 576], scalarType: .float32)
        let out = try await runner.call("main", ["audio": input, "state_in": state], outputs: ["prob", "state_out"])
        state = out[1]
        context = Array(frame.suffix(64))
        let prob = out[0]
        return prob.view(as: Float.self).withUnsafePointer { p, _, _ in p[0] }
    }
}
