import CoreML
import Foundation

/// One greedy RNN-T decode's prediction-network state on the step asset (`decoder` + `joint` functions, CPU):
/// every input and output is a preallocated `MLMultiArray` (outputs via `outputBackings`), so a step allocates no
/// tensors. One fixed input set and one output set; the new (h, c) is copied back into the inputs after each step
/// (2 × 320 fp16). Alternating two buffer sets instead (outputs of one step fed as the inputs of the next, no copy)
/// made every `prediction` ~15 µs slower (48 vs 33 µs back to back on M4, 230 vs 147 µs in bursts after idle;
/// `soroka-bench step-profile`). Calls are synchronous, serialized per step model by `lock`.
final class CoreMLRNNTStep {
    /// Serializes synchronous predictions on shared step models (dictation and calls decode concurrently).
    final class StepLock: Sendable {
        let lock = NSLock()
    }

    private let decoder: MLModel
    private let jointModel: MLModel
    private let lock: StepLock
    private let hidden: Int
    private let token: MLMultiArray
    /// State inputs, and the outputs copied back into them after each step.
    private let h: MLMultiArray
    private let c: MLMultiArray
    private let hOut: MLMultiArray
    private let cOut: MLMultiArray
    private let decoderOut: MLMultiArray
    private let decoderInputs: MLFeatureProvider
    private let decoderOptions = MLPredictionOptions()
    private let frame: MLMultiArray
    private let logits: MLMultiArray
    /// Joint inputs: the encoder frame and the last `predict`'s `decoder_out` backing, fed as is.
    private let jointInputs: MLFeatureProvider
    private let jointOptions = MLPredictionOptions()

    init(decoder: MLModel, joint: MLModel, lock: StepLock, hidden: Int, vocab: Int) throws {
        self.decoder = decoder
        jointModel = joint
        self.lock = lock
        self.hidden = hidden
        let array = CoreMLBuffers.zeros
        let token = try array([1, 1], .int32)
        let h = try array([1, 1, hidden], .float16), c = try array([1, 1, hidden], .float16)
        let hOut = try array([1, 1, hidden], .float16), cOut = try array([1, 1, hidden], .float16)
        let decoderOut = try array([1, hidden], .float16)
        (self.token, self.h, self.c, self.hOut, self.cOut, self.decoderOut) = (token, h, c, hOut, cOut, decoderOut)
        decoderInputs = try MLDictionaryFeatureProvider(dictionary: [
            "token": MLFeatureValue(multiArray: token), "h": MLFeatureValue(multiArray: h), "c": MLFeatureValue(multiArray: c)])
        decoderOptions.outputBackings = ["decoder_out": decoderOut, "h_out": hOut, "c_out": cOut]
        let frame = try array([1, hidden], .float16)
        self.frame = frame
        logits = try array([1, vocab], .float16)
        jointInputs = try MLDictionaryFeatureProvider(dictionary: [
            "encoder_frame": MLFeatureValue(multiArray: frame), "decoder_out": MLFeatureValue(multiArray: decoderOut)])
        jointOptions.outputBackings = ["token_logits": logits]
    }

    /// Runs `decoder` on `token` from the current (h, c) and advances it; returns `decoder_out` as Float.
    @discardableResult
    func predict(_ tokenID: Int) throws -> [Float] {
        token.withUnsafeMutableBytes { raw, _ in raw.storeBytes(of: Int32(tokenID), as: Int32.self) }
        lock.lock.lock()
        defer { lock.lock.unlock() }
        let result = try decoder.prediction(from: decoderInputs, options: decoderOptions)
        try CoreMLBuffers.settle(result, "decoder_out", into: decoderOut)
        try CoreMLBuffers.settle(result, "h_out", into: hOut)
        try CoreMLBuffers.settle(result, "c_out", into: cOut)
        CoreMLBuffers.copy(hOut, into: h)
        CoreMLBuffers.copy(cOut, into: c)
        return CoreMLBuffers.floats16(decoderOut, count: hidden)
    }

    /// Model `joint` logits for one encoder frame against the last `predict` output (call `predict` first).
    func joint(frame values: ArraySlice<Float>) throws -> [Float] {
        CoreMLBuffers.write(values, into: frame)
        lock.lock.lock()
        defer { lock.lock.unlock() }
        let result = try jointModel.prediction(from: jointInputs, options: jointOptions)
        try CoreMLBuffers.settle(result, "token_logits", into: logits)
        return CoreMLBuffers.floats16(logits, count: logits.count)
    }
}
