import CoreAI
import CoreML
import Foundation
import SorokaCore

/// Parakeet's prediction network + joint on the step asset (`decoder` + `joint`, CPU), behind the runtime:
/// `CoreAITransducerStep` (macOS 27, `NDArray`s fed straight back, the calls of the original loop) or
/// `CoreMLTransducerStep` (preallocated `MLMultiArray`s). The state is a value: the streaming lookahead decodes from a
/// copy that is thrown away. `ParakeetEngine`'s greedy loop is generic over it.
protocol TransducerStepSession {
    associatedtype State
    /// Decoder state after the blank (start) token from zero (h, c).
    func initialState(blank: Int) async throws -> State
    /// Runs `decoder` on `token` from `state`.
    func predict(_ token: Int, _ state: State) async throws -> State
    /// `joint` for one encoder frame (fp16 row, `hidden` values) against the state's decoder output: argmax token,
    /// argmax duration index (TDT; nil without `duration_logits`) and the token logits when `logits` is set.
    func joint(_ frame: ArraySlice<Float16>, _ state: State, logits: Bool) async throws -> (token: Int, duration: Int?, logits: [Float]?)
}

extension TransducerStepSession {
    /// Index of the largest of `count` fp16 values.
    static func argmax(_ p: UnsafePointer<Float16>, count: Int) -> Int {
        var best = 0
        var bestValue = p[0]
        for i in 1..<count where p[i] > bestValue {
            bestValue = p[i]
            best = i
        }
        return best
    }
}

@available(macOS 27, *)
struct CoreAITransducerStep: TransducerStepSession {
    struct State {
        var decoderOut: NDArray
        var h: NDArray
        var c: NDArray
    }

    let runner: CoreAIRunner
    let layers: Int
    let hidden: Int
    let durations: Bool

    func initialState(blank: Int) async throws -> State {
        let zeros = NDArray.copying([Float16](repeating: 0, count: layers * hidden), shape: [layers, 1, hidden], scalarType: .float16)
        return try await predict(blank, State(decoderOut: zeros, h: zeros, c: zeros))
    }

    func predict(_ token: Int, _ state: State) async throws -> State {
        let out = try await runner.call("decoder", [
            "token": NDArray(scalars: [Int32(token)], shape: [1, 1]), "h": state.h, "c": state.c,
        ], outputs: ["decoder_out", "h_out", "c_out"])
        return State(decoderOut: out[0], h: out[1], c: out[2])
    }

    func joint(_ frame: ArraySlice<Float16>, _ state: State, logits: Bool) async throws -> (token: Int, duration: Int?, logits: [Float]?) {
        let input = NDArray.copying(Array(frame), shape: [1, hidden], scalarType: .float16)
        let out = try await runner.call("joint", ["encoder_frame": input, "decoder_out": state.decoderOut],
                                        outputs: durations ? ["token_logits", "duration_logits"] : ["token_logits"])
        return (ParakeetEngine.argmax(out[0]), durations ? ParakeetEngine.argmax(out[1]) : nil,
                logits ? CoreAIRunner.floats(from: out[0]) : nil)
    }
}

/// Core ML: one set of preallocated fp16 `MLMultiArray`s per session (inputs written in place, outputs via
/// `outputBackings`), synchronous `prediction`s (~0.1 ms decoder, ~0.02 ms joint on the CPU) serialized per step model
/// by the runner's `stepLock` (dictation and captions decode concurrently on one shared step runner). The state is
/// plain fp16 arrays, copied in and out per decoder call (2 × 2 × 640 values).
final class CoreMLTransducerStep: TransducerStepSession, @unchecked Sendable {
    struct State {
        var decoderOut: [Float16]
        var h: [Float16]
        var c: [Float16]
    }

    private let decoder: MLModel
    private let jointModel: MLModel
    private let lock: CoreMLRNNTStep.StepLock
    private let hidden: Int
    private let stateCount: Int
    private let vocab: Int
    private let durationCount: Int
    private let token: MLMultiArray
    private let h: MLMultiArray
    private let c: MLMultiArray
    private let decoderOut: MLMultiArray
    private let hOut: MLMultiArray
    private let cOut: MLMultiArray
    private let decoderInputs: MLFeatureProvider
    private let decoderOptions = MLPredictionOptions()
    private let frame: MLMultiArray
    private let jointDecoderOut: MLMultiArray
    private let tokenLogits: MLMultiArray
    private let durationLogits: MLMultiArray?
    private let jointInputs: MLFeatureProvider
    private let jointOptions = MLPredictionOptions()

    init(runner: CoreMLRunner) throws {
        guard let decoder = runner.loadedModel("decoder"), let joint = runner.loadedModel("joint") else {
            throw SorokaError.invalidModel("\(runner.url.lastPathComponent) has no decoder/joint functions")
        }
        func shape(_ model: MLModel, _ name: String, output: Bool) throws -> [Int] {
            let features = output ? model.modelDescription.outputDescriptionsByName : model.modelDescription.inputDescriptionsByName
            guard let constraint = features[name]?.multiArrayConstraint else {
                throw SorokaError.invalidModel("\(runner.url.lastPathComponent): no '\(name)'")
            }
            return constraint.shape.map(\.intValue)
        }
        self.decoder = decoder
        jointModel = joint
        lock = runner.stepLock
        let stateShape = try shape(decoder, "h", output: false)          // [layers, 1, hidden]
        let logitsShape = try shape(joint, "token_logits", output: true)  // [1, vocab]
        hidden = stateShape.last ?? 640
        stateCount = stateShape.reduce(1, *)
        vocab = logitsShape.reduce(1, *)
        let durationShape = joint.modelDescription.outputDescriptionsByName["duration_logits"]?.multiArrayConstraint?.shape.map(\.intValue)
        durationCount = durationShape?.reduce(1, *) ?? 0
        let token = try CoreMLBuffers.zeros([1, 1], .int32)
        let h = try CoreMLBuffers.zeros(stateShape, .float16), c = try CoreMLBuffers.zeros(stateShape, .float16)
        let decoderOut = try CoreMLBuffers.zeros([1, hidden], .float16)
        let hOut = try CoreMLBuffers.zeros(stateShape, .float16), cOut = try CoreMLBuffers.zeros(stateShape, .float16)
        (self.token, self.h, self.c, self.decoderOut, self.hOut, self.cOut) = (token, h, c, decoderOut, hOut, cOut)
        decoderInputs = try MLDictionaryFeatureProvider(dictionary: [
            "token": MLFeatureValue(multiArray: token), "h": MLFeatureValue(multiArray: h), "c": MLFeatureValue(multiArray: c)])
        decoderOptions.outputBackings = ["decoder_out": decoderOut, "h_out": hOut, "c_out": cOut]
        let frame = try CoreMLBuffers.zeros([1, hidden], .float16)
        let jointDecoderOut = try CoreMLBuffers.zeros([1, hidden], .float16)
        let tokenLogits = try CoreMLBuffers.zeros(logitsShape, .float16)
        let durationLogits = try durationShape.map { try CoreMLBuffers.zeros($0, .float16) }
        (self.frame, self.jointDecoderOut, self.tokenLogits, self.durationLogits) = (frame, jointDecoderOut, tokenLogits, durationLogits)
        jointInputs = try MLDictionaryFeatureProvider(dictionary: [
            "encoder_frame": MLFeatureValue(multiArray: frame), "decoder_out": MLFeatureValue(multiArray: jointDecoderOut)])
        var backings: [String: Any] = ["token_logits": tokenLogits]
        if let durationLogits { backings["duration_logits"] = durationLogits }
        jointOptions.outputBackings = backings
    }

    func initialState(blank: Int) async throws -> State {
        let zeros = [Float16](repeating: 0, count: stateCount)
        return try runDecoder(blank, State(decoderOut: [Float16](repeating: 0, count: hidden), h: zeros, c: zeros))
    }

    func predict(_ tokenID: Int, _ state: State) async throws -> State { try runDecoder(tokenID, state) }

    func joint(_ values: ArraySlice<Float16>, _ state: State, logits: Bool) async throws -> (token: Int, duration: Int?, logits: [Float]?) {
        try runJoint(values, state, logits: logits)
    }

    private func runDecoder(_ tokenID: Int, _ state: State) throws -> State {
        lock.lock.lock()
        defer { lock.lock.unlock() }
        token.withUnsafeMutableBytes { raw, _ in raw.storeBytes(of: Int32(tokenID), as: Int32.self) }
        Self.store(state.h, into: h)
        Self.store(state.c, into: c)
        let result = try decoder.prediction(from: decoderInputs, options: decoderOptions)
        try CoreMLBuffers.settle(result, "decoder_out", into: decoderOut)
        try CoreMLBuffers.settle(result, "h_out", into: hOut)
        try CoreMLBuffers.settle(result, "c_out", into: cOut)
        return State(decoderOut: Self.load(decoderOut, hidden), h: Self.load(hOut, stateCount), c: Self.load(cOut, stateCount))
    }

    private func runJoint(_ values: ArraySlice<Float16>, _ state: State, logits: Bool) throws -> (token: Int, duration: Int?, logits: [Float]?) {
        lock.lock.lock()
        defer { lock.lock.unlock() }
        Self.store(values, into: frame)
        Self.store(state.decoderOut[...], into: jointDecoderOut)
        let result = try jointModel.prediction(from: jointInputs, options: jointOptions)
        try CoreMLBuffers.settle(result, "token_logits", into: tokenLogits)
        let k = tokenLogits.withUnsafeBytes { Self.argmax($0.bindMemory(to: Float16.self).baseAddress!, count: vocab) }
        var duration: Int?
        if let durationLogits {
            try CoreMLBuffers.settle(result, "duration_logits", into: durationLogits)
            duration = durationLogits.withUnsafeBytes { Self.argmax($0.bindMemory(to: Float16.self).baseAddress!, count: durationCount) }
        }
        return (k, duration, logits ? CoreMLBuffers.floats16(tokenLogits, count: vocab) : nil)
    }

    private static func store(_ values: [Float16], into array: MLMultiArray) { store(values[...], into: array) }

    private static func store(_ values: ArraySlice<Float16>, into array: MLMultiArray) {
        array.withUnsafeMutableBytes { raw, _ in
            values.withUnsafeBytes { raw.copyMemory(from: $0) }
        }
    }

    private static func load(_ array: MLMultiArray, _ count: Int) -> [Float16] {
        array.withUnsafeBytes { Array($0.bindMemory(to: Float16.self).prefix(count)) }
    }
}
