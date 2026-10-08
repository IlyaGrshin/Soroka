import Foundation
import SorokaCore

/// Where a model runs. Soroka's own type (no Core AI import), so engines, routing and the app compile for macOS 26;
/// each backend maps it to its runtime (`ComputeUnitKind` on Core AI, `MLComputeUnits` on Core ML).
/// Case names equal `ComputeUnitKind`'s, so `String(describing:)` keys (load events, shared-runner keys) are unchanged.
public enum ComputeUnit: String, Sendable, Hashable, CaseIterable {
    case cpu, gpu, neuralEngine
}

/// Backend-neutral surface of one loaded model asset, as engines use it on the Float32 path: run one function on
/// Float32 tensors, read the declared shapes. `CoreAIRunner` (macOS 27) conforms; a `CoreMLRunner` (macOS 26) will.
///
/// Implementations must serialize `run` calls per runner (overlapping calls into one ANE model can hang), reuse
/// output buffers per input shape (Core AI leaks IOSurface otherwise) and emit `ModelLoadEvents` while loading.
/// The step-wise decoder hot path (`NDArray` in, `NDArray` out, no conversion) is not part of this protocol yet:
/// engines reach it through `CoreAIRunner` behind `#available(macOS 27, *)` (plan.md, «macOS 26: аудит API и шов раннера»).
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

/// Picks the model runtime for this OS. Today: Core AI on macOS 27, nothing on macOS 26 (loads throw
/// `SorokaError.unsupported`); the Core ML backend plugs in here.
public enum ModelRuntime {
    /// A model backend exists on this OS.
    public static var isAvailable: Bool {
        if #available(macOS 27, *) { return true }
        return false
    }

    static func unavailable() -> SorokaError { .unsupported("on-device models need macOS 27 (Core AI)") }

    /// Shared runner per asset and load options (see `CoreAIRunner.shared`).
    public static func shared(url: URL, functionName: String = "main", computeUnit: ComputeUnit? = nil,
                              expectFrequentReshapes: Bool = false, only: Set<String>? = nil,
                              cpuBridgeAfter: Duration? = nil) async throws -> any ModelRunner {
        guard #available(macOS 27, *) else { throw unavailable() }
        return try await CoreAIRunner.shared(url: url, functionName: functionName, computeUnit: computeUnit?.coreAI,
                                             expectFrequentReshapes: expectFrequentReshapes, only: only,
                                             cpuBridgeAfter: cpuBridgeAfter)
    }

    /// A runner of its own (not shared with other engines).
    public static func load(url: URL, computeUnit: ComputeUnit? = nil) async throws -> any ModelRunner {
        guard #available(macOS 27, *) else { throw unavailable() }
        return try await CoreAIRunner(url: url, computeUnit: computeUnit?.coreAI)
    }

    /// Prepares models ahead of use, one at a time (see `CoreAIRunner.prewarm`). No-op without a backend.
    @discardableResult
    public static func prewarm(_ requests: [ModelPrewarmRequest], priority: TaskPriority = .utility) -> Task<Void, Never> {
        guard #available(macOS 27, *) else { return Task {} }
        return CoreAIRunner.prewarm(requests, priority: priority)
    }

    /// Device architecture of ahead-of-time compiled add-ons (`AIModel.deviceArchitectureName`); nil without Core AI.
    public static var deviceArchitectureName: String? {
        guard #available(macOS 27, *) else { return nil }
        return CoreAIRunner.deviceArchitectureName
    }
}
