import Foundation

/// Where a model runs. Soroka's own type, mapped to `MLComputeUnits` by `CoreMLRunner`; `String(describing:)` keys
/// (load events, shared-runner keys) use the case names.
public enum ComputeUnit: String, Sendable, Hashable, CaseIterable {
    case cpu, gpu, neuralEngine
}

/// Surface of one loaded model asset, as engines use it on the Float32 path: run one function on Float32 tensors, read
/// the declared shapes. `CoreMLRunner` (`.mlmodelc`) conforms.
///
/// Implementations must serialize `run` calls per runner (overlapping calls into one ANE model can hang), reuse
/// buffers per input shape and emit `ModelLoadEvents` while loading. The step-wise decoder hot path is not part of
/// this protocol: engines reach it through `CoreMLRunner` (`rnntStep`, `loadedModel`, preallocated `MLMultiArray`s),
/// see `RNNTStepSession` and plan.md «macOS 26: раннер Core ML и GigaAM».
public protocol ModelRunner: AnyObject, Sendable {
    var url: URL { get }
    /// All loaded functions of the asset (static-shape buckets `encoder_5s` …, `decoder`/`joint`).
    var functionNames: [String] { get }
    var loadMilliseconds: Double { get }
    var loadSource: ModelLoadSource { get }
    /// Declared shape of an input of the primary function (dynamic dims are ≤ 0).
    func inputShape(_ name: String) -> [Int]?
    var inputNames: [String] { get }
    var outputNames: [String] { get }
    /// True while a Neural-Engine runner serves from its CPU bridge.
    var isBridgedOnCPU: Bool { get async }
    /// Runs `function` (default: the primary one) with Float32 inputs; returns `output` as Float32 + shape.
    func run(inputs: [String: (values: [Float], shape: [Int])], output: String,
             function name: String?) async throws -> (values: [Float], shape: [Int])
}

extension ModelRunner {
    public func run(inputs: [String: (values: [Float], shape: [Int])], output: String) async throws -> (values: [Float], shape: [Int]) {
        try await run(inputs: inputs, output: output, function: nil)
    }
}

/// Model loading. Core ML (`.mlmodelc`) is the only runtime, on macOS 15, 26 and 27: Core AI (`.aimodel`) was
/// removed in 0.2.5 (plan.md «Core AI удалён (0.2.5)»). Packs that an older app installed for Core AI on macOS 27 hold
/// no `.mlmodelc`, so to this app they are not installed until `RuntimeMigration` replaces them.
public enum ModelRuntime {
    /// Shared runner per asset and load options (`CoreMLRunner.shared`).
    public static func shared(url: URL, functionName: String = "main", computeUnit: ComputeUnit? = nil,
                              only: Set<String>? = nil, cpuBridgeAfter: Duration? = nil) async throws -> any ModelRunner {
        try await CoreMLRunner.shared(url: url, functionName: functionName, computeUnit: computeUnit, only: only,
                                      cpuBridgeAfter: cpuBridgeAfter)
    }

    /// Model files were replaced at the same paths (a pack update): later `shared(url:…)` requests load the new files
    /// instead of reusing a runner loaded from the old ones. Engines keep the runners they hold until they are dropped,
    /// so call this between sessions, then rebuild the engines.
    public static func forgetSharedRunners() {
        CoreMLRunner.forgetShared()
    }

    /// A runner of its own (not shared with other engines).
    public static func load(url: URL, computeUnit: ComputeUnit? = nil) async throws -> any ModelRunner {
        try await CoreMLRunner(url: url, computeUnit: computeUnit)
    }

    /// Prepares models ahead of use, one at a time (`CoreMLRunner.prewarm`). Missing files are skipped.
    @discardableResult
    public static func prewarm(_ requests: [ModelPrewarmRequest], priority: TaskPriority = .utility) -> Task<Void, Never> {
        CoreMLRunner.prewarm(requests, priority: priority)
    }
}

/// Strided → contiguous Float copy (`strides` in elements), shared by the runners. Contiguous inputs take one pass.
enum StridedCopy {
    static func gather<T>(_ pointer: UnsafePointer<T>, shape: [Int], strides: [Int], _ convert: (T) -> Float) -> [Float] {
        let count = shape.reduce(1, *)
        var contiguous = true
        var expected = 1
        for axis in shape.indices.reversed() where shape[axis] > 1 {
            if strides[axis] != expected { contiguous = false }
            expected *= shape[axis]
        }
        if contiguous { return UnsafeBufferPointer(start: pointer, count: count).map(convert) }
        var out = [Float](repeating: 0, count: count)
        guard count > 0, let last = shape.indices.last else { return out }
        var index = [Int](repeating: 0, count: shape.count)
        var offset = 0
        var i = 0
        while i < count {
            // Copy one innermost row, then advance the outer counters.
            for j in 0..<shape[last] { out[i + j] = convert(pointer[offset + j * strides[last]]) }
            i += shape[last]
            var axis = last - 1
            while axis >= 0 {
                index[axis] += 1
                offset += strides[axis]
                if index[axis] < shape[axis] { break }
                offset -= strides[axis] * shape[axis]
                index[axis] = 0
                axis -= 1
            }
        }
        return out
    }
}
