import CoreML
import Foundation
import SorokaAudio
import SorokaCore

/// Silero VAD v6 (MIT), explicit-state Core ML asset `.mlmodelc` from `Tools/convert/silero_vad/coreml`.
/// 512-sample windows (32 ms) with a 64-sample context; CPU only (~40 µs/window; the ANE/GPU are ~10× slower for this
/// net).
public actor SileroVAD: VoiceActivityDetector {
    public nonisolated let frameSize = 512
    private let step: CoreMLSileroStep
    private var context = [Float](repeating: 0, count: 64)

    /// - Parameter modelURL: the `.mlmodelc`.
    public init(modelURL: URL) async throws {
        step = try await CoreMLSileroStep(url: modelURL)
    }

    public func reset() async {
        context = [Float](repeating: 0, count: 64)
        await step.reset()
    }

    public func speechProbability(_ frame: [Float]) async throws -> Float {
        let p = try await step.probability(context + frame)
        context = Array(frame.suffix(64))
        return p
    }
}

/// Core ML: preallocated fp32 `MLMultiArray`s, one input set and one output set (`outputBackings`), `state_out` copied
/// back into `state_in` after each window (256 floats); synchronous `prediction` on the CPU; a window allocates no
/// tensors. Alternating two state buffers instead (no copy) made each `prediction` slower (as `CoreMLRNNTStep`).
/// One window of the explicit-state network: `audio` [1, 576] (context + frame) and the carried state [2, 1, 128].
/// Used from the `SileroVAD` actor only.
final class CoreMLSileroStep: @unchecked Sendable {
    private let runner: CoreMLRunner
    private let model: MLModel
    private let audio: MLMultiArray
    private let state: MLMultiArray
    private let stateOut: MLMultiArray
    private let prob: MLMultiArray
    private let inputs: MLFeatureProvider
    private let options = MLPredictionOptions()

    init(url: URL) async throws {
        runner = try await CoreMLRunner(url: url, computeUnit: .cpu)
        guard let model = runner.loadedModel("main") else { throw SorokaError.invalidModel("\(url.lastPathComponent): no main") }
        self.model = model
        let audio = try CoreMLBuffers.zeros([1, 576], .float32)
        let state = try CoreMLBuffers.zeros([2, 1, 128], .float32)
        let stateOut = try CoreMLBuffers.zeros([2, 1, 128], .float32)
        let prob = try CoreMLBuffers.zeros([1, 1], .float32)
        (self.audio, self.state, self.stateOut, self.prob) = (audio, state, stateOut, prob)
        inputs = try MLDictionaryFeatureProvider(dictionary: ["audio": MLFeatureValue(multiArray: audio),
                                                              "state_in": MLFeatureValue(multiArray: state)])
        options.outputBackings = ["prob": prob, "state_out": stateOut]
    }

    func reset() async {
        CoreMLBuffers.fill(state, 0)
    }

    func probability(_ samples: [Float]) async throws -> Float { try run(samples) }

    /// Synchronous `prediction` (~40 µs on the CPU; the async overload would add a hop per window).
    private func run(_ samples: [Float]) throws -> Float {
        CoreMLBuffers.write(samples[...], into: audio)
        let result = try model.prediction(from: inputs, options: options)
        try CoreMLBuffers.settle(result, "state_out", into: stateOut)
        CoreMLBuffers.copy(stateOut, into: state)
        guard let p = result.featureValue(for: "prob")?.multiArrayValue else { throw SorokaError.invalidModel("missing output 'prob'") }
        return CoreMLRunner.floats(from: p).first ?? 0
    }
}
