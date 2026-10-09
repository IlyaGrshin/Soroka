import Foundation
import SorokaCore
import SorokaMetrics

/// Semantic end-of-utterance detector: probability that the speaker finished the phrase.
public protocol TurnDetector: Sendable {
    /// P(turn complete) for audio (16 kHz mono) that ends at the current moment, trailing silence included.
    func completionProbability(_ samples: [Float]) async throws -> Float
}

/// Smart Turn v3.2 (pipecat-ai, BSD-2-Clause): Whisper-tiny encoder + attention pooling, 8 M params,
/// Core ML asset from `Tools/convert/smart_turn/coreml` (`smart_turn_v3_2_fp16.mlmodelc` + `mel_filters.f32` in the same directory).
/// Static input [1, 80, 800] (last 8 s) → ANE (~1.5 ms/call; CPU fp16 ~3.9 ms).
public final class SmartTurnDetector: TurnDetector, Sendable {
    public static let windowSamples = 128_000
    private let runner: any ModelRunner
    private let frontend: LogMelFrontend

    public init(modelURL: URL, computeUnit: ComputeUnit = .neuralEngine) async throws {
        let filters = try LogMelFrontend.readFloats(modelURL.deletingLastPathComponent().appending(path: "mel_filters.f32"))
        frontend = try LogMelFrontend(config: Self.frontendConfig, filters: filters)
        runner = try await ModelRuntime.load(url: modelURL, computeUnit: computeUnit)
    }

    /// Whisper log-mel, 80 bins; `validFramesOnly` drops the trailing STFT frame (128 000 samples → 800 frames).
    static let frontendConfig = FrontendConfig(sampleRate: 16_000, nFFT: 400, winLength: 400, hopLength: 160, nMels: 80,
                                               window: "hann", center: true, padMode: "reflect", power: 2, logType: "log10",
                                               logClampMin: 1e-10, logOffset: 0, normalize: "none", validFramesOnly: true)

    public func completionProbability(_ samples: [Float]) async throws -> Float {
        let start = Timestamp.now()
        let input = features(samples)
        let featuresDone = Timestamp.now()
        let out = try await runner.run(inputs: ["input_features": (input, [1, 80, 800])], output: "prob")
        let end = Timestamp.now()
        PerfRecorder.shared.record("smart_turn.frontend_ms", start.milliseconds(to: featuresDone))
        PerfRecorder.shared.record("smart_turn.model_ms", featuresDone.milliseconds(to: end))
        return out.values.first ?? 0
    }

    /// Reference front end (`inference.py`): last 8 s zero-padded at the start, waveform normalized to zero mean /
    /// unit variance over the whole window, Whisper log-mel (log10, floor at max − 8, (x + 4) / 4). Layout [80, 800].
    public func features(_ samples: [Float]) -> [Float] {
        let window = Self.windowSamples
        var x = [Float](repeating: 0, count: window)
        let tail = samples.suffix(window)
        x.replaceSubrange((window - tail.count)..<window, with: tail)
        // Mean/variance in Double: the reference computes them in float64 over 128 000 samples.
        var sum = 0.0, sumSquares = 0.0
        for v in x { sum += Double(v); sumSquares += Double(v) * Double(v) }
        let mean = sum / Double(window)
        let variance = max(sumSquares / Double(window) - mean * mean, 0)
        let scale = Float(1 / (variance + 1e-7).squareRoot())
        let shift = Float(mean)
        for i in x.indices { x[i] = (x[i] - shift) * scale }
        var (values, _) = frontend.features(x)
        let floor = (values.max() ?? 0) - 8
        for i in values.indices { values[i] = (Swift.max(values[i], floor) + 4) / 4 }
        return values
    }
}
