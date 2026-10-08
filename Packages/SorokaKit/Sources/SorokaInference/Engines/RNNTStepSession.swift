import CoreAI
import CoreML
import Foundation
import SorokaCore
import Synchronization

/// One greedy RNN-T decode's prediction-network state on the step asset (`decoder` + `joint` functions, CPU), behind
/// the runtime: `CoreAIRNNTStep` (macOS 27, `NDArray`s fed straight back) or `CoreMLRNNTStep` (preallocated
/// `MLMultiArray`s, double-buffered state). The decode loops are generic over it, so each runtime's calls are
/// specialized, not dispatched through an existential.
protocol RNNTStepSession {
    /// Runs `decoder` on `token` from the current (h, c) and advances it; returns `decoder_out` as Float.
    mutating func predict(_ token: Int) async throws -> [Float]
    /// Model `joint` logits for one encoder frame. `decoderOut` is used when this session has not produced the
    /// decoder output itself (LSTM run in Swift); otherwise the last `predict` output is fed as is.
    mutating func joint(frame: ArraySlice<Float>, decoderOut: [Float]) async throws -> [Float]
}

@available(macOS 27, *)
struct CoreAIRNNTStep: RNNTStepSession {
    let runner: CoreAIRunner
    private var h: NDArray
    private var c: NDArray
    private var tokenInput = NDArray(scalars: [Int32(0)], shape: [1, 1])
    private var frameInput: NDArray
    /// The last `decoder_out` as the model returned it (fed to `joint` without a round trip through Float).
    private var lastDecoderOut: NDArray?

    init(runner: CoreAIRunner, hidden: Int) {
        self.runner = runner
        let zeros = NDArray.copying([Float16](repeating: 0, count: hidden), shape: [1, 1, hidden], scalarType: .float16)
        h = zeros
        c = zeros
        frameInput = NDArray(shape: [1, hidden], scalarType: .float16)
    }

    mutating func predict(_ token: Int) async throws -> [Float] {
        tokenInput.overwrite(with: [Int32(token)])
        let out = try await runner.call("decoder", ["token": tokenInput, "h": h, "c": c],
                                        outputs: ["decoder_out", "h_out", "c_out"])
        h = out[1]
        c = out[2]
        lastDecoderOut = out[0]
        return CoreAIRunner.floats(from: out[0])
    }

    mutating func joint(frame: ArraySlice<Float>, decoderOut: [Float]) async throws -> [Float] {
        frameInput.overwrite(with: frame.map(Float16.init))
        let dec = lastDecoderOut ?? NDArray.copying(decoderOut.map(Float16.init), shape: [1, decoderOut.count], scalarType: .float16)
        let out = try await runner.call("joint", ["encoder_frame": frameInput, "decoder_out": dec], outputs: ["token_logits"])[0]
        return CoreAIRunner.floats(from: out)
    }
}

/// Core ML step session: every input and output is a preallocated `MLMultiArray` (outputs via `outputBackings`), the
/// LSTM state alternates between two buffer sets (outputs of one step are the inputs of the next), so a step allocates
/// no tensors. Calls are synchronous `prediction`s (~0.06–0.09 ms on the CPU), serialized per step model by `lock`.
struct CoreMLRNNTStep: RNNTStepSession {
    private let buffers: Buffers

    init(decoder: MLModel, joint: MLModel, lock: StepLock, hidden: Int, vocab: Int) throws {
        buffers = try Buffers(decoder: decoder, joint: joint, lock: lock, hidden: hidden, vocab: vocab)
    }

    mutating func predict(_ token: Int) async throws -> [Float] { try buffers.predict(token) }

    mutating func joint(frame: ArraySlice<Float>, decoderOut: [Float]) async throws -> [Float] {
        try buffers.joint(frame: frame, decoderOut: decoderOut)
    }

    /// Serializes synchronous predictions on shared step models (dictation and calls decode concurrently).
    final class StepLock: Sendable {
        let lock = NSLock()
    }

    private final class Buffers {
        let decoder: MLModel
        let jointModel: MLModel
        let lock: StepLock
        let hidden: Int
        let token: MLMultiArray
        /// State sets A and B: step n reads one and writes the other.
        let h: [MLMultiArray]
        let c: [MLMultiArray]
        let decoderOut: MLMultiArray
        let decoderInputs: [MLFeatureProvider]
        let decoderOptions: [MLPredictionOptions]
        var current = 0
        var predicted = false
        let frame: MLMultiArray
        /// Joint `decoder_out` input when the LSTM ran in Swift.
        let externalDecoderOut: MLMultiArray
        let logits: MLMultiArray
        let jointOwnInputs: MLFeatureProvider
        let jointExternalInputs: MLFeatureProvider
        let jointOptions = MLPredictionOptions()

        init(decoder: MLModel, joint: MLModel, lock: StepLock, hidden: Int, vocab: Int) throws {
            self.decoder = decoder
            jointModel = joint
            self.lock = lock
            self.hidden = hidden
            func array(_ shape: [Int], _ type: MLMultiArrayDataType) throws -> MLMultiArray {
                let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
                a.withUnsafeMutableBytes { raw, _ in _ = raw.initializeMemory(as: UInt8.self, repeating: 0) }
                return a
            }
            let token = try array([1, 1], .int32)
            let h = [try array([1, 1, hidden], .float16), try array([1, 1, hidden], .float16)]
            let c = [try array([1, 1, hidden], .float16), try array([1, 1, hidden], .float16)]
            let decoderOut = try array([1, hidden], .float16)
            self.token = token
            self.h = h
            self.c = c
            self.decoderOut = decoderOut
            decoderInputs = try (0..<2).map { i in
                try MLDictionaryFeatureProvider(dictionary: ["token": MLFeatureValue(multiArray: token),
                                                             "h": MLFeatureValue(multiArray: h[i]), "c": MLFeatureValue(multiArray: c[i])])
            }
            decoderOptions = (0..<2).map { i in
                let options = MLPredictionOptions()
                options.outputBackings = ["decoder_out": decoderOut, "h_out": h[1 - i], "c_out": c[1 - i]]
                return options
            }
            let frame = try array([1, hidden], .float16)
            let externalDecoderOut = try array([1, hidden], .float16)
            self.frame = frame
            self.externalDecoderOut = externalDecoderOut
            logits = try array([1, vocab], .float16)
            jointOwnInputs = try MLDictionaryFeatureProvider(dictionary: [
                "encoder_frame": MLFeatureValue(multiArray: frame), "decoder_out": MLFeatureValue(multiArray: decoderOut)])
            jointExternalInputs = try MLDictionaryFeatureProvider(dictionary: [
                "encoder_frame": MLFeatureValue(multiArray: frame), "decoder_out": MLFeatureValue(multiArray: externalDecoderOut)])
            jointOptions.outputBackings = ["token_logits": logits]
        }

        func predict(_ tokenID: Int) throws -> [Float] {
            token.withUnsafeMutableBytes { raw, _ in raw.storeBytes(of: Int32(tokenID), as: Int32.self) }
            let i = current
            lock.lock.lock()
            defer { lock.lock.unlock() }
            let result = try decoder.prediction(from: decoderInputs[i], options: decoderOptions[i])
            try Self.settle(result, "decoder_out", into: decoderOut)
            try Self.settle(result, "h_out", into: h[1 - i])
            try Self.settle(result, "c_out", into: c[1 - i])
            current = 1 - i
            predicted = true
            return Self.floats(decoderOut, count: hidden)
        }

        func joint(frame values: ArraySlice<Float>, decoderOut external: [Float]) throws -> [Float] {
            Self.write(values, into: frame)
            if !predicted { Self.write(external[...], into: externalDecoderOut) }
            let inputs = predicted ? jointOwnInputs : jointExternalInputs
            lock.lock.lock()
            defer { lock.lock.unlock() }
            let result = try jointModel.prediction(from: inputs, options: jointOptions)
            try Self.settle(result, "token_logits", into: logits)
            return Self.floats(logits, count: logits.count)
        }

        /// Core ML writes into the output backing; if it handed back another array, copy it there.
        static func settle(_ result: MLFeatureProvider, _ name: String, into backing: MLMultiArray) throws {
            guard let array = result.featureValue(for: name)?.multiArrayValue else {
                throw SorokaError.invalidModel("missing output '\(name)'")
            }
            guard array !== backing else { return }
            let values = CoreMLRunner.floats(from: array)
            write(values[...], into: backing)
        }

        static func write(_ values: ArraySlice<Float>, into array: MLMultiArray) {
            array.withUnsafeMutableBytes { raw, _ in
                let out = raw.bindMemory(to: Float16.self)
                for (i, v) in values.enumerated() { out[i] = Float16(v) }
            }
        }

        static func floats(_ array: MLMultiArray, count: Int) -> [Float] {
            array.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Float16.self)
                return (0..<count).map { Float(p[$0]) }
            }
        }
    }
}
