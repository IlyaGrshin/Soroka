import Foundation
import SorokaCore
import Synchronization

/// Where a model runs. Soroka's own type (no Core AI import), so engines, routing and the app compile for macOS 26;
/// each backend maps it to its runtime (`ComputeUnitKind` on Core AI, `MLComputeUnits` on Core ML).
/// Case names equal `ComputeUnitKind`'s, so `String(describing:)` keys (load events, shared-runner keys) are unchanged.
public enum ComputeUnit: String, Sendable, Hashable, CaseIterable {
    case cpu, gpu, neuralEngine
}

/// Backend-neutral surface of one loaded model asset, as engines use it on the Float32 path: run one function on
/// Float32 tensors, read the declared shapes. `CoreAIRunner` (macOS 27, `.aimodel`) and `CoreMLRunner` (macOS 26+,
/// `.mlmodelc`) conform.
///
/// Implementations must serialize `run` calls per runner (overlapping calls into one ANE model can hang), reuse
/// output buffers per input shape (Core AI leaks IOSurface otherwise) and emit `ModelLoadEvents` while loading.
/// The step-wise decoder hot path is not part of this protocol: engines reach it through the concrete runner
/// (`CoreAIRunner.call` with `NDArray`s behind `#available(macOS 27, *)`, `CoreMLRunner.stepModel` with preallocated
/// `MLMultiArray`s), see `RNNTStepSession` and plan.md «macOS 26: раннер Core ML и GigaAM».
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

/// Picks the model runtime and asset format: Core ML (`.mlmodelc`) on every OS, macOS 15, 26 and 27 (decision
/// 2026-10-09, plan.md «Core ML везде»). Core AI (`.aimodel`, macOS 27 only) runs only when forced:
/// `SOROKA_RUNTIME=coreai` (bench, tests) or `setPreferred(.coreAI)` (the Dev app reads the `modelRuntime` default).
/// Engines and routing keep naming the Core AI asset; `asset(for:)` maps `<name>.aimodel` to its Core ML sibling
/// `<name>.mlmodelc` (same directory, same base name).
///
/// Migration (`coreAIFallback`): on macOS 27, apps before Core ML everywhere installed the packs' base (Core AI)
/// files. Until the pack update replaces them with the `coreml` variant (`ModelDelivery`), an asset whose `.mlmodelc`
/// is missing loads its `.aimodel`, so dictation keeps working while the new files download. Never when forced.
public enum ModelRuntime {
    public enum Kind: String, Sendable, CaseIterable {
        case coreAI = "coreai"
        case coreML = "coreml"
    }

    /// Core AI exists on this OS (macOS 27).
    public static var coreAIAvailable: Bool {
        if #available(macOS 27, *) { return true }
        return false
    }

    private static let preferred = Mutex<Kind?>(nil)

    /// Forces a runtime (`.coreAI` is ignored before macOS 27); nil = the default, Core ML.
    /// Call before the first model is resolved or loaded.
    public static func setPreferred(_ kind: Kind?) {
        preferred.withLock { $0 = kind }
    }

    /// The forced runtime: `SOROKA_RUNTIME`, else `setPreferred`; nil = not forced.
    static var requested: Kind? {
        let env = ProcessInfo.processInfo.environment["SOROKA_RUNTIME"].flatMap { Kind(rawValue: $0.lowercased()) }
        return env ?? preferred.withLock { $0 }
    }

    /// Runtime models load with: Core ML, or Core AI when forced on macOS 27.
    public static var active: Kind { resolve(requested: requested, coreAIAvailable: coreAIAvailable) }

    /// Core AI only when requested and available; everything else runs on Core ML.
    static func resolve(requested: Kind?, coreAIAvailable: Bool) -> Kind {
        requested == .coreAI && coreAIAvailable ? .coreAI : .coreML
    }

    /// An asset without its `.mlmodelc` loads its `.aimodel` (Core AI) instead: macOS 27, runtime not forced.
    public static var coreAIFallback: Bool { fallback(requested: requested, coreAIAvailable: coreAIAvailable) }

    static func fallback(requested: Kind?, coreAIAvailable: Bool) -> Bool { requested == nil && coreAIAvailable }

    /// A model backend exists on this OS (Core ML is everywhere; kept for callers that gate on it).
    public static var isAvailable: Bool { true }

    public static func unavailable() -> SorokaError { .unsupported("this model needs macOS 27 (Core AI)") }

    /// Asset for the active runtime. Core ML: `<name>.aimodel` → `<name>.mlmodelc` next to it (missing → the load reports
    /// `modelNotFound`, routing sees the model as not installed), or the `.aimodel` itself while it is the only one of
    /// the two on disk (`coreAIFallback`). Other URLs are unchanged.
    public static func asset(for url: URL) -> URL { asset(for: url, runtime: active, fallback: coreAIFallback) }

    static func asset(for url: URL, runtime: Kind, fallback: Bool = false,
                      exists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }) -> URL {
        guard runtime == .coreML, url.pathExtension == "aimodel" else { return url }
        let sibling = url.deletingPathExtension().appendingPathExtension("mlmodelc")
        if fallback, !exists(sibling), exists(url) { return url }
        return sibling
    }

    /// Relative model path (routing / pack layout) for the active runtime (see `asset(for:)`), as a list to try.
    public static func candidates(_ relative: String) -> [String] {
        candidates(relative, runtime: active, fallback: coreAIFallback)
    }

    static func candidates(_ relative: String, runtime: Kind, fallback: Bool = false) -> [String] {
        guard runtime == .coreML, relative.hasSuffix(".aimodel") else { return [relative] }
        let sibling = String(relative.dropLast("aimodel".count)) + "mlmodelc"
        return fallback ? [sibling, relative] : [sibling]
    }

    /// Shared runner per asset and load options (`CoreAIRunner.shared` / `CoreMLRunner.shared`). `url` may name the
    /// Core AI asset: it is mapped with `asset(for:)`.
    public static func shared(url: URL, functionName: String = "main", computeUnit: ComputeUnit? = nil,
                              expectFrequentReshapes: Bool = false, only: Set<String>? = nil,
                              cpuBridgeAfter: Duration? = nil) async throws -> any ModelRunner {
        let url = asset(for: url)
        if url.pathExtension == "mlmodelc" {
            return try await CoreMLRunner.shared(url: url, functionName: functionName, computeUnit: computeUnit,
                                                 only: only, cpuBridgeAfter: cpuBridgeAfter)
        }
        guard #available(macOS 27, *) else { throw unavailable() }
        return try await CoreAIRunner.shared(url: url, functionName: functionName, computeUnit: computeUnit?.coreAI,
                                             expectFrequentReshapes: expectFrequentReshapes, only: only,
                                             cpuBridgeAfter: cpuBridgeAfter)
    }

    /// Model files were replaced at the same paths (a pack update): later `shared(url:…)` requests load the new files
    /// instead of reusing a runner loaded from the old ones. Engines keep the runners they hold until they are dropped,
    /// so call this between sessions, then rebuild the engines.
    public static func forgetSharedRunners() {
        CoreMLRunner.forgetShared()
        if #available(macOS 27, *) { CoreAIRunner.forgetShared() }
    }

    /// A runner of its own (not shared with other engines).
    public static func load(url: URL, computeUnit: ComputeUnit? = nil) async throws -> any ModelRunner {
        let url = asset(for: url)
        if url.pathExtension == "mlmodelc" { return try await CoreMLRunner(url: url, computeUnit: computeUnit) }
        guard #available(macOS 27, *) else { throw unavailable() }
        return try await CoreAIRunner(url: url, computeUnit: computeUnit?.coreAI)
    }

    /// Prepares models ahead of use, one at a time (`CoreAIRunner.prewarm` / `CoreMLRunner.prewarm`); URLs are
    /// mapped with `asset(for:)`. Assets this OS cannot run are skipped.
    @discardableResult
    public static func prewarm(_ requests: [ModelPrewarmRequest], priority: TaskPriority = .utility) -> Task<Void, Never> {
        let mapped = requests.map { request in
            var request = request
            request.url = asset(for: request.url)
            return request
        }
        let coreML = mapped.filter { $0.url.pathExtension == "mlmodelc" }
        let coreAI = mapped.filter { $0.url.pathExtension != "mlmodelc" }
        let first = CoreMLRunner.prewarm(coreML, priority: priority)
        guard #available(macOS 27, *), !coreAI.isEmpty else { return first }
        return Task(priority: priority) {
            await first.value // one compile at a time across both runtimes
            await CoreAIRunner.prewarm(coreAI, priority: priority).value
        }
    }

    /// Device architecture of ahead-of-time compiled add-ons (`AIModel.deviceArchitectureName`); nil without Core AI
    /// (Core ML has no AOT add-ons: the ANE program is compiled on first load and cached by Core ML).
    public static var deviceArchitectureName: String? {
        guard #available(macOS 27, *), active == .coreAI else { return nil }
        return CoreAIRunner.deviceArchitectureName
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
