import CoreAI
import CoreML
import Foundation
import SorokaCore
import SorokaInference

/// Where the time of one RNN-T decoder step goes (the LSTM `decoder` function of a step asset): Core ML buffer
/// patterns vs Core AI, back to back or in bursts (`--burst n --idle ms`: n steps, then idle, as the dictation decoder
/// runs once per pass). Found this way (M4, 2026-10-09): feeding one step's output backings as the next step's inputs
/// (two alternating buffer sets) costs ~15 µs per `prediction` over one fixed set with the state copied back.
///   soroka-bench step-profile --model <…_step_fp16.mlmodelc> [--aimodel <…_step_fp16.aimodel>] [--calls 20000]
///                             [--burst 30 --idle 20] [--units cpu,gpu,all,ane] [--hidden 320]
///   --functions decoder,joint: each function alone on zero inputs; --stateful 1: a decoder with h/c as `MLState`
enum StepProfileSuite {
    struct Timing {
        var calls: Int
        var burst: Int
        var idle: Int

        func measure(_ label: String, _ step: () throws -> Void) async throws {
            for _ in 0..<200 { try step() } // warm
            var times: [Double] = []
            for i in 0..<calls {
                if burst > 0, i % burst == 0 { try await Task.sleep(for: .milliseconds(idle)) }
                let t0 = Timestamp.now()
                try step()
                times.append(t0.milliseconds(to: .now()) * 1000)
            }
            Self.print(label, times)
        }

        static func print(_ label: String, _ values: [Double]) {
            let times = values.sorted()
            Swift.print(String(format: "  %-46@ mean %6.2f µs  P50 %6.2f  P95 %6.2f  P99 %6.2f", label as NSString,
                               times.reduce(0, +) / Double(times.count), times[times.count / 2],
                               times[times.count * 95 / 100], times[times.count * 99 / 100]))
        }
    }

    static func run(_ args: Arguments) async throws {
        let url = URL(filePath: try args.require("model"))
        let timing = Timing(calls: args.int("calls", default: 20_000), burst: args.int("burst", default: 0),
                            idle: args.int("idle", default: 20))
        let hidden = args.int("hidden", default: 320)
        print(String(format: "step-profile: %@, %d calls%@", url.lastPathComponent, timing.calls,
                     timing.burst > 0 ? String(format: ", bursts of %d with %d ms idle", timing.burst, timing.idle) : ""))
        if let functions = args.string("functions") {
            for function in functions.split(separator: ",").map(String.init) { try await zeroInputs(url, function, timing) }
            return
        }
        if args.int("stateful", default: 0) == 1 { return try await stateful(url, hidden: hidden, timing) }
        for unit in args.string("units", default: "cpu").split(separator: ",").map(String.init) {
            for fast in [true, false] {
                let model = try await load(url, "decoder", units: unit, fast: fast)
                print("Core ML decoder, units \(unit), \(fast ? "fast" : "default"):")
                let probe = try DecoderProbe(model: model, hidden: hidden)
                try await timing.measure("two alternating buffer sets (before)", probe.alternating)
                try await timing.measure("one buffer set, state copied back (now)", probe.copyBack)
                try await timing.measure("fixed inputs, separate outputs", probe.fixed)
            }
        }
        if #available(macOS 27, *), let aimodel = args.string("aimodel") {
            try await coreAI(URL(filePath: aimodel), hidden: hidden, timing)
        }
    }

    static func load(_ url: URL, _ function: String, units: String = "cpu", fast: Bool = true) async throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = switch units {
        case "gpu": .cpuAndGPU
        case "all": .all
        case "ane": .cpuAndNeuralEngine
        default: .cpuOnly
        }
        if fast { configuration.optimizationHints.specializationStrategy = .fastPrediction }
        if function != "main" { configuration.functionName = function }
        return try await MLModel.load(contentsOf: url, configuration: configuration)
    }

    /// One function on zero inputs, preallocated output backings.
    static func zeroInputs(_ url: URL, _ function: String, _ timing: Timing) async throws {
        let model = try await load(url, function)
        func arrays(_ features: [String: MLFeatureDescription]) throws -> [String: MLMultiArray] {
            try features.compactMapValues { feature in
                try feature.multiArrayConstraint.map { try CoreMLProbeArrays.zeros($0.shape, $0.dataType) }
            }
        }
        let provider = try MLDictionaryFeatureProvider(
            dictionary: try arrays(model.modelDescription.inputDescriptionsByName).mapValues { MLFeatureValue(multiArray: $0) })
        let options = MLPredictionOptions()
        options.outputBackings = try arrays(model.modelDescription.outputDescriptionsByName)
        try await timing.measure("function \(function)") { _ = try model.prediction(from: provider, options: options) }
    }

    /// A decoder exported with h/c as Core ML states (token in, decoder_out out).
    static func stateful(_ url: URL, hidden: Int, _ timing: Timing) async throws {
        let model = try await load(url, "decoder")
        let state = model.makeState()
        let token = try CoreMLProbeArrays.zeros([1, 1], .int32)
        let provider = try MLDictionaryFeatureProvider(dictionary: ["token": MLFeatureValue(multiArray: token)])
        let options = MLPredictionOptions()
        options.outputBackings = ["decoder_out": try CoreMLProbeArrays.zeros([1, hidden as NSNumber], .float16)]
        try await timing.measure("stateful decoder") { _ = try model.prediction(from: provider, using: state, options: options) }
    }

    @available(macOS 27, *)
    static func coreAI(_ url: URL, hidden: Int, _ timing: Timing) async throws {
        let runner = try await CoreAIRunner(url: url, computeUnit: .cpu, only: ["decoder", "joint"])
        var h = NDArray.copying([Float16](repeating: 0, count: hidden), shape: [1, 1, hidden], scalarType: .float16)
        var c = h
        let token = NDArray(scalars: [Int32(5)], shape: [1, 1])
        var times: [Double] = []
        for i in 0..<(timing.calls + 200) {
            if timing.burst > 0, i % timing.burst == 0 { try await Task.sleep(for: .milliseconds(timing.idle)) }
            let t0 = Timestamp.now()
            let out = try await runner.call("decoder", ["token": token, "h": h, "c": c], outputs: ["decoder_out", "h_out", "c_out"])
            (h, c) = (out[1], out[2])
            _ = CoreAIRunner.floats(from: out[0])
            if i >= 200 { times.append(t0.milliseconds(to: .now()) * 1000) }
        }
        print("Core AI decoder, cpu:")
        Timing.print("call + floats", times)
    }
}

private enum CoreMLProbeArrays {
    static func zeros(_ shape: [NSNumber], _ type: MLMultiArrayDataType) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape, dataType: type)
        array.withUnsafeMutableBytes { raw, _ in raw.initializeMemory(as: UInt8.self, repeating: 0) }
        return array
    }

    static func copy(_ source: MLMultiArray, into target: MLMultiArray) {
        source.withUnsafeBytes { src in
            target.withUnsafeMutableBytes { dst, _ in dst.copyMemory(from: UnsafeRawBufferPointer(rebasing: src.prefix(dst.count))) }
        }
    }
}

/// The decoder step's buffer patterns: two alternating sets (outputs of a step are the next step's inputs), one set
/// with the state copied back (`CoreMLRNNTStep` now), and fixed inputs (the floor).
private final class DecoderProbe {
    let model: MLModel
    let h: [MLMultiArray]
    let c: [MLMultiArray]
    let hOut: MLMultiArray
    let cOut: MLMultiArray
    let inputs: [MLFeatureProvider]
    let alternatingOptions: [MLPredictionOptions]
    let separateOptions = MLPredictionOptions()
    var index = 0

    init(model: MLModel, hidden: Int) throws {
        self.model = model
        let zeros = CoreMLProbeArrays.zeros
        let state: [NSNumber] = [1, 1, hidden as NSNumber]
        let token = try zeros([1, 1], .int32)
        token.withUnsafeMutableBytes { raw, _ in raw.storeBytes(of: Int32(5), as: Int32.self) }
        let h = [try zeros(state, .float16), try zeros(state, .float16)]
        let c = [try zeros(state, .float16), try zeros(state, .float16)]
        let out = try zeros([1, hidden as NSNumber], .float16)
        (self.h, self.c) = (h, c)
        (hOut, cOut) = (try zeros(state, .float16), try zeros(state, .float16))
        inputs = try (0..<2).map { i in
            try MLDictionaryFeatureProvider(dictionary: ["token": MLFeatureValue(multiArray: token),
                                                         "h": MLFeatureValue(multiArray: h[i]), "c": MLFeatureValue(multiArray: c[i])])
        }
        alternatingOptions = (0..<2).map { i in
            let options = MLPredictionOptions()
            options.outputBackings = ["decoder_out": out, "h_out": h[1 - i], "c_out": c[1 - i]]
            return options
        }
        separateOptions.outputBackings = ["decoder_out": out, "h_out": hOut, "c_out": cOut]
    }

    func alternating() throws {
        _ = try model.prediction(from: inputs[index], options: alternatingOptions[index])
        index = 1 - index
    }

    func copyBack() throws {
        _ = try model.prediction(from: inputs[0], options: separateOptions)
        CoreMLProbeArrays.copy(hOut, into: h[0])
        CoreMLProbeArrays.copy(cOut, into: c[0])
    }

    func fixed() throws { _ = try model.prediction(from: inputs[1], options: separateOptions) }
}
