import CoreML
import Foundation
import SorokaCore
import SorokaMetrics
import Synchronization

/// Where a model runs. Soroka's own type, mapped to `MLComputeUnits` by `CoreMLRunner.units`; `String(describing:)`
/// keys (load events, shared-runner keys) use the case names.
public enum ComputeUnit: String, Sendable, Hashable, CaseIterable {
    case cpu, gpu, neuralEngine
}

/// Owns the functions of one compiled Core ML model (`.mlmodelc`, multifunction: one `MLModel` per function via
/// `MLModelConfiguration.functionName`) and runs them on Float32 tensors. The only model runtime, on macOS 15, 26
/// and 27 (Core AI was removed in 0.2.5, plan.md «Core AI удалён (0.2.5)»). Packs that an older app installed for
/// Core AI hold no `.mlmodelc`, so to this app they are not installed until `RuntimeMigration` replaces them.
///
/// What it guarantees:
/// - `run` calls are serialized per runner (`AsyncGate`, urgent first, cancelled waiters leave the queue);
/// - inputs and outputs live in preallocated `MLMultiArray`s per function and input shape (`outputBackings`), so a
///   warm call allocates no tensors, and Core ML never sees an input array freed while it still reads it;
/// - loads emit `ModelLoadEvents`; Neural-Engine loads go through one process-wide gate (one ANE compile at a time);
/// - CPU bridge: Core ML loads one model at a time per process, so a CPU model cannot be loaded while an ANE compile
///   runs (measured: the bridge's first call waited 13 s for the 5 s bucket's compile). A Neural-Engine runner allowed
///   to bridge (`cpuBridge`) therefore decides up front: when `ANECompileLog` has no record of this process
///   having compiled every function of the asset on this OS build, it loads the first function's `cpuOnly` model
///   (~1 s), returns, and in the background loads the other CPU models, then each ANE function in
///   `orderedFunctions` order (streaming windows, then buckets from the smallest), switching every function to the ANE
///   as soon as it is ready. With a record it loads the ANE models directly (0.2 s per GigaAM bucket from Core ML's
///   cache). Specialization (`CoreMLSpecialization.policy`: default on the ANE, fast on the CPU); cold ANE compile
///   on M4 with it: GigaAM ~58 s for all five buckets, Parakeet ~70 s for four functions. Each CPU load writes a
///   large program into Core ML's cache (GigaAM 442 MB per bucket, Parakeet 1.2 GB per function); once a function runs on the ANE its CPU program is removed
///   (`CoreMLProgramCache`), and `removeCPUBridgeLeftovers` does the same at launch for a run that quit midway;
/// - a function that fails to load on the ANE is loaded on the CPU (`model.coreml_ane_failed`): there is no cache entry
///   to purge (Core ML keeps small ANE bundles in `~/Library/Caches/<bundle ID>/com.apple.e5rt.e5bundlecache`, the
///   ANE programs themselves in the system cache, and recompiles on its own when an entry is stale).
///
/// `loadSource`: `.cache` when every function loaded within 1 s (Core ML's ANE program cache), else `.jit` (compiled
/// now). Core ML has no ahead-of-time add-ons.
///
/// A class with locked state rather than an actor, so step sessions and introspection never queue behind a running
/// prediction; `run` calls are serialized by `gate`, the lock only guards the tables.
public final class CoreMLRunner: Sendable {
    public let url: URL
    /// The primary function (`run`'s default, `inputShape`, `inputNames`, `outputNames`).
    public let functionName: String
    /// All loaded functions of the asset (static-shape buckets `encoder_5s` …, `decoder`/`joint`).
    public let functionNames: [String]
    public let loadMilliseconds: Double
    public let loadSource: ModelLoadSource
    public let computeUnit: ComputeUnit?
    /// IO of every function (identical on every compute unit).
    private let specs: [String: FunctionSpec]
    private struct State {
        /// Active model per function (a bridged function is replaced once its ANE model is ready).
        var models: [String: LoadedModel]
        /// Functions still served by their CPU bridge model.
        var bridged: Set<String>
        /// Preallocated inputs and output backings per function + input shapes (used under `gate` only).
        var buffers: [String: IOBuffers] = [:]
    }
    private let state: Mutex<State>
    /// True while a Neural-Engine runner serves from its CPU bridge.
    public var isBridgedOnCPU: Bool { state.withLock { !$0.bridged.isEmpty } }
    private let gate = AsyncGate()

    /// One ANE compile at a time in this process (CLAUDE.md: a full-graph ANE compile can hang the Mac).
    static let aneLoadGate = AsyncGate()

    /// - Parameters:
    ///   - only: load just these functions (nil = all).
    ///   - cpuBridge: Neural-Engine runners only: serve from CPU models while the ANE compiles (see the type).
    public init(url: URL, computeUnit: ComputeUnit? = nil, only: Set<String>? = nil, cpuBridge: Bool = false) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else { throw SorokaError.modelNotFound(url.path) }
        let start = Timestamp.now()
        let unitName = computeUnit.map { String(describing: $0) } ?? "default"
        let load = ModelLoadEvents.makeLoad(url: url, unit: unitName)
        ModelLoadEvents.emit(load, .started)
        let names: [String]
        let specs: [String: FunctionSpec]
        var models: [String: LoadedModel] = [:]
        var bridge = false
        do {
            names = try await Self.functionNames(url: url, only: only)
            specs = try await Self.specs(url: url, functions: names)
            let units = Self.units(computeUnit)
            bridge = cpuBridge && computeUnit == .neuralEngine
                && !names.allSatisfy { ANECompileLog.shared.contains(url: url, function: $0, units: units) }
            if bridge {
                models[names[0]] = try await Self.loadFunction(url: url, name: names[0], units: .cpuOnly)
                PerfRecorder.shared.record("model.cpu_bridge", 1)
            } else {
                for name in names { models[name] = try await Self.loadFunction(url: url, name: name, units: units) }
            }
        } catch {
            ModelLoadEvents.emit(load, .failed(String(describing: error)))
            throw error
        }
        self.url = url
        self.computeUnit = computeUnit
        // "main" = a single-function model; a multifunction asset defaults to its first function in load order.
        self.functionName = names.contains("main") ? "main" : names[0]
        self.functionNames = names.sorted()
        self.specs = specs
        self.state = Mutex(State(models: models, bridged: bridge ? Set(names) : []))
        self.loadMilliseconds = start.milliseconds(to: .now())
        self.loadSource = loadMilliseconds < 1000 * Double(max(1, names.count)) ? .cache : .jit
        PerfRecorder.shared.record(.modelLoad, loadMilliseconds)
        DevProbe.modelLoaded(url.lastPathComponent, computeUnit: unitName,
                             source: "coreml." + loadSource.rawValue + (bridge ? "+cpuBridge" : ""),
                             milliseconds: loadMilliseconds)
        if bridge {
            ModelLoadEvents.emit(load, .cpuBridged)
            let units = Self.units(computeUnit)
            Task { await self.handOver(names, units: units, since: start, load: load) }
        } else {
            ModelLoadEvents.emit(load, .ready(source: loadSource, milliseconds: loadMilliseconds))
        }
    }

    /// Bridged runner: functions whose ANE program is already cached (a previous run quit mid-preparation) switch
    /// first, with no CPU model; then the remaining CPU models (a CPU load waits behind any ANE compile), then each
    /// other function on the ANE, switched over as soon as it is ready (a function that fails keeps its CPU model).
    /// Once done, the CPU models are gone (replaced) and their programs are removed from Core ML's cache.
    private func handOver(_ names: [String], units: MLComputeUnits, since start: Timestamp, load: ModelLoad) async {
        let cached = names.filter { ANECompileLog.shared.contains(url: url, function: $0, units: units) }
        for name in names.dropFirst() where !cached.contains(name) && state.withLock({ $0.models[name] == nil }) {
            if let cpu = try? await Self.loadFunction(url: url, name: name, units: .cpuOnly) {
                state.withLock { state in
                    if state.models[name] == nil { state.models[name] = cpu }
                }
            }
        }
        var onANE = Set<String>()
        for name in cached + names.filter({ !cached.contains($0) }) {
            do {
                let model = try await Self.loadFunction(url: url, name: name, units: units)
                state.withLock { state in
                    state.models[name] = model
                    state.bridged.remove(name)
                }
                onANE.insert(name)
            } catch {
                _ = state.withLock { $0.bridged.remove(name) } // `run` keeps its CPU model
            }
        }
        if onANE.count < names.count { PerfRecorder.shared.record("model.ane_bridge_failed", 1) }
        PerfRecorder.shared.record("model.ane_ready_ms", start.milliseconds(to: .now()))
        DevProbe.modelLoaded(url.lastPathComponent, computeUnit: "neuralEngine", source: "aneReady",
                             milliseconds: start.milliseconds(to: .now()))
        ModelLoadEvents.emit(load, .ready(source: .jit, milliseconds: start.milliseconds(to: .now())))
        Self.removeCPUPrograms(model: url, functions: onANE, after: .seconds(15))
    }

    /// Removes the CPU bridge's programs of `functions` (on the ANE now) from Core ML's cache, in the background at
    /// utility priority, after `delay` (a CPU load that just finished may still be writing). Only functions that
    /// `ANECompileLog` still records for the asset as it is on disk then: its key has the asset's modification date,
    /// so after a pack update replaced the files at the same path (`CoreMLRunner.forgetShared`) nothing is
    /// removed until the new model is compiled for the ANE; the old model's programs (same path) go then too.
    /// Counts and bytes only go to the metrics. `SOROKA_KEEP_CPU_BRIDGE_CACHE=1` keeps them (A/B).
    @discardableResult
    static func removeCPUPrograms(model: URL, functions: Set<String>, after delay: Duration = .zero) -> Task<Int64, Never> {
        Task.detached(priority: .utility) {
            guard !functions.isEmpty, ProcessInfo.processInfo.environment["SOROKA_KEEP_CPU_BRIDGE_CACHE"] != "1" else { return 0 }
            if delay > .zero { try? await Task.sleep(for: delay) }
            let units = units(.neuralEngine)
            let compiled = functions.filter { ANECompileLog.shared.contains(url: model, function: $0, units: units) }
            let removal = CoreMLProgramCache.removeCPUPrograms(model: model, functions: compiled)
            if removal.bundles > 0 {
                PerfRecorder.shared.record("model.cpu_bridge_freed_mb", Double(removal.bytes) / 1_000_000)
                if ProcessInfo.processInfo.environment["SOROKA_DEBUG"] != nil {
                    print("Core ML \(model.lastPathComponent): removed \(removal.bundles) CPU programs, \(removal.bytes / 1_000_000) MB")
                }
            }
            return removal.bytes
        }
    }

    /// Size of this process's Core ML program cache (bench, diagnostics).
    public static var programCacheMegabytes: Int { Int(CoreMLProgramCache.allocatedSize(CoreMLProgramCache.directory) / 1_000_000) }

    /// At launch: removes CPU bridge programs left by an earlier run (one that quit before its bridge finished) for
    /// the functions of `models` that `ANECompileLog` records as compiled for the ANE. Other assets and functions are
    /// left alone. Returns the bytes freed.
    public static func removeCPUBridgeLeftovers(models: [URL]) async -> Int64 {
        var freed: Int64 = 0
        for model in Set(models) where model.pathExtension == "mlmodelc" && FileManager.default.fileExists(atPath: model.path) {
            guard let names = try? await functionNames(url: model, only: nil) else { continue }
            freed += await removeCPUPrograms(model: model, functions: Set(names)).value // filtered by ANECompileLog
        }
        return freed
    }

    // MARK: - Loading

    static func units(_ unit: ComputeUnit?) -> MLComputeUnits {
        switch unit {
        case .cpu?: .cpuOnly
        case .gpu?: .cpuAndGPU
        case .neuralEngine?: .cpuAndNeuralEngine
        case nil: .all
        }
    }

    /// Function names of a compiled model in load order (`orderedFunctions`); "main" for a single-function model.
    public static func functionNames(url: URL, only: Set<String>?) async throws -> [String] {
        let all = try await MLModelAsset(url: url).functionNames
        if all.isEmpty { return ["main"] }
        let wanted = all.filter { only?.contains($0) ?? true }
        guard !wanted.isEmpty else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has none of \(only?.sorted() ?? []) (has \(all))")
        }
        return orderedFunctions(wanted)
    }

    /// Load and compile order: streaming windows first (captions and live partials wait for them; a prewarm of the
    /// whole Parakeet asset used to compile them last, after ~2.5 min of offline buckets), then the rest with numeric
    /// parts compared as numbers (encoder_5s < encoder_10s < … < encoder_30s), then by name.
    static func orderedFunctions(_ names: [String]) -> [String] {
        func key(_ name: String) -> (Int, Int) { (name.contains("stream") ? 0 : 1, Int(name.filter(\.isNumber)) ?? -1) }
        return names.sorted { key($0) != key($1) ? key($0) < key($1) : $0 < $1 }
    }

    static func specs(url: URL, functions: [String]) async throws -> [String: FunctionSpec] {
        let asset = try MLModelAsset(url: url)
        var out: [String: FunctionSpec] = [:]
        for name in functions {
            // "main" = a single-function model (see `functionNames`).
            let description = name == "main" ? try await asset.modelDescription : try await asset.modelDescription(of: name)
            out[name] = FunctionSpec(description)
        }
        return out
    }

    /// Loads one function. Neural-Engine loads (which may compile) go through `aneLoadGate`; an ANE failure falls back
    /// to the CPU.
    static func loadFunction(url: URL, name: String, units: MLComputeUnits) async throws -> LoadedModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        // `.fastPrediction` on the CPU, the default strategy on the ANE (a third to a half of the cold compile).
        CoreMLSpecialization.policy(units: units).apply(to: configuration)
        if name != "main" { configuration.functionName = name } // "main" = a single-function model
        let function = "\(url.lastPathComponent)/\(name)"
        guard units != .cpuOnly else { return try await loadLogged(function, on: "CPU", url: url, configuration: configuration) }
        do {
            // A hang shows in the log as «waiting» (another compile holds the gate) or «loading» with no «loaded».
            modelsLog.info("\(function, privacy: .public) on the Neural Engine: waiting for the compile gate")
            let model = try await aneLoadGate.run {
                try await loadLogged(function, on: "the Neural Engine", url: url, configuration: configuration)
            }
            ANECompileLog.shared.record(url: url, function: name, units: units)
            return model
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            modelsLog.error("""
                \(function, privacy: .public) failed on the Neural Engine, using the CPU: \
                \(ModelLoadEvents.loggable(String(describing: error)), privacy: .public)
                """)
            if ProcessInfo.processInfo.environment["SOROKA_DEBUG"] != nil {
                print("Core ML \(url.lastPathComponent)/\(name) failed on \(units.rawValue), using the CPU:", error)
            }
            PerfRecorder.shared.record("model.coreml_ane_failed", 1)
            configuration.computeUnits = .cpuOnly
            return try await loadLogged(function, on: "CPU", url: url, configuration: configuration)
        }
    }

    /// `MLModel.load` between «loading» and «loaded in … ms» lines (`modelsLog`).
    private static func loadLogged(_ function: String, on unit: String, url: URL,
                                   configuration: MLModelConfiguration) async throws -> LoadedModel {
        let start = Timestamp.now()
        modelsLog.info("\(function, privacy: .public) on \(unit, privacy: .public): loading")
        let model = LoadedModel(try await MLModel.load(contentsOf: url, configuration: configuration))
        modelsLog.info("\(function, privacy: .public) on \(unit, privacy: .public): loaded in \(Int(start.milliseconds(to: .now()))) ms")
        return model
    }

    /// Loads (and so compiles for the ANE and caches) each model in the background, one at a time; the models are
    /// released afterwards, so a later runner loads from Core ML's cache. Missing files are skipped.
    @discardableResult
    public static func prewarm(_ requests: [ModelPrewarmRequest], priority: TaskPriority = .utility) -> Task<Void, Never> {
        let loads = requests.filter { FileManager.default.fileExists(atPath: $0.url.path) }.map { request in
            (request, ModelLoadEvents.makeLoad(url: request.url, unit: request.computeUnit.map { String(describing: $0) } ?? "default"))
        }
        for (_, load) in loads { ModelLoadEvents.emit(load, .queued) }
        return Task.detached(priority: priority) {
            for (request, load) in loads {
                let start = Timestamp.now()
                ModelLoadEvents.emit(load, .started)
                do {
                    let names = try await functionNames(url: request.url, only: request.only)
                    for name in names { _ = try await loadFunction(url: request.url, name: name, units: units(request.computeUnit)) }
                    let ms = start.milliseconds(to: .now())
                    ModelLoadEvents.emit(load, .ready(source: ms < 1000 * Double(names.count) ? .cache : .jit, milliseconds: ms))
                    PerfRecorder.shared.record("model.prewarm_ms", ms)
                } catch {
                    ModelLoadEvents.emit(load, .failed(String(describing: error)))
                    PerfRecorder.shared.record("model.prewarm_failed", 1)
                }
            }
        }
    }

    // MARK: - Introspection

    /// Declared shape of an input of the primary function (dynamic dims are ≤ 0).
    public func inputShape(_ name: String) -> [Int]? { specs[functionName]?.inputs[name]?.shape }
    /// Declared input shapes of `function` (bench: latency per function).
    public func inputShapes(function: String) -> [String: [Int]] { specs[function]?.inputs.mapValues(\.shape) ?? [:] }
    public var inputNames: [String] { specs[functionName].map { $0.inputs.keys.sorted() } ?? [] }
    public var outputNames: [String] { specs[functionName].map { $0.outputs.keys.sorted() } ?? [] }

    // MARK: - Float32 path

    /// Runs `function` (default: the primary one) with Float32 inputs; returns `output` as Float32 + shape. Calls are
    /// serialized per runner (overlapping calls into one ANE model can hang).
    public func run(inputs: [String: (values: [Float], shape: [Int])], output: String,
                    function name: String? = nil) async throws -> (values: [Float], shape: [Int]) {
        try await gate.acquire()
        defer { gate.release() }
        let name = name ?? functionName
        guard let spec = specs[name] else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has no function '\(name)'")
        }
        if state.withLock({ $0.models[name] == nil }) { // bridged: CPU model until the ANE one is ready
            let cpu = try await Self.loadFunction(url: url, name: name, units: .cpuOnly)
            state.withLock { state in
                if state.models[name] == nil { state.models[name] = cpu } // the ANE model may have arrived meanwhile
            }
        }
        let key = name + "|" + inputs.keys.sorted().map { "\($0)=\(inputs[$0]!.shape)" }.joined(separator: ";")
        let (loaded, cached) = state.withLock { ($0.models[name], $0.buffers[key]) }
        guard let model = loaded else {
            throw SorokaError.invalidModel("\(url.lastPathComponent): function '\(name)' is not loaded")
        }
        let io: IOBuffers
        if let cached {
            io = cached
        } else {
            io = try IOBuffers(spec: spec, shapes: inputs.mapValues(\.shape), model: url.lastPathComponent)
            state.withLock { $0.buffers[key] = io }
        }
        for (input, value) in inputs {
            guard value.values.count == value.shape.reduce(1, *) else {
                throw SorokaError.invalidModel("input '\(input)': \(value.values.count) values for shape \(value.shape)")
            }
            try io.write(input, value.values)
        }
        return try await io.predict(model, output: output)
    }

    /// The active model of `function` for step sessions that call `prediction` directly (CPU step assets, Silero); nil
    /// while a bridged function has no model yet.
    func loadedModel(_ function: String) -> MLModel? {
        state.withLock { $0.models[function]?.model }
    }

    /// Serializes the synchronous step predictions of every decode on this runner (`CoreMLRNNTStep`,
    /// `CoreMLTransducerStep`).
    let stepLock = CoreMLRNNTStep.StepLock()

    /// A greedy RNN-T step session on this runner's `decoder` and `joint` functions (`cpuOnly` step asset), with its own
    /// preallocated buffers; the calls bypass the `run` queue (they are microseconds, on the CPU).
    func rnntStep(hidden: Int, vocab: Int) throws -> CoreMLRNNTStep {
        let (decoder, joint) = state.withLock { ($0.models["decoder"], $0.models["joint"]) }
        guard let decoder, let joint else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has no decoder/joint functions")
        }
        return try CoreMLRNNTStep(decoder: decoder.model, joint: joint.model, lock: stepLock, hidden: hidden, vocab: vocab)
    }

    /// Float32 copy of a multi-array in logical (row-major) order (strided arrays are gathered).
    public static func floats(from array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        switch array.dataType {
        case .float16:
            return array.withUnsafeBytes { raw in
                StridedCopy.gather(raw.bindMemory(to: Float16.self).baseAddress!, shape: shape, strides: strides) { Float($0) }
            }
        case .float32:
            return array.withUnsafeBytes { raw in
                StridedCopy.gather(raw.bindMemory(to: Float.self).baseAddress!, shape: shape, strides: strides) { $0 }
            }
        case .int32:
            return array.withUnsafeBytes { raw in
                StridedCopy.gather(raw.bindMemory(to: Int32.self).baseAddress!, shape: shape, strides: strides) { Float($0) }
            }
        default:
            preconditionFailure("Unsupported output data type \(array.dataType.rawValue)")
        }
    }
}

/// A loaded `MLModel`. Core ML's predictions are thread-safe; the box lets a model cross isolation domains (loads run
/// in tasks, the runner actor keeps them), which the non-`Sendable` Objective-C class cannot.
final class LoadedModel: @unchecked Sendable {
    let model: MLModel

    init(_ model: MLModel) { self.model = model }
}

/// Which (asset, function, compute units) this process name has loaded on the ANE on this OS build, i.e. which have an
/// ANE program in Core ML's cache (kept per process name / bundle ID and OS build). A missing record means the next load
/// compiles (seconds to a minute), so a runner bridges on the CPU first. A stale record (Core ML purged its cache) only
/// costs the bridge: the load then compiles while the caller waits. Stored in `~/Library/Caches/<process>-coreml-ane.json`.
final class ANECompileLog: Sendable {
    static let shared = ANECompileLog(file: URL.cachesDirectory.appending(path: "\(ProcessInfo.processInfo.processName)-coreml-ane.json"))

    private let file: URL
    private let keys: Mutex<Set<String>>

    init(file: URL) {
        self.file = file
        let saved = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([String].self, from: $0) } ?? []
        keys = Mutex(Set(saved))
    }

    /// Asset path, size and modification date (a re-exported asset compiles again), function, units, OS build, and the
    /// specialization when it is not `.fastPrediction` (a program compiled with the other strategy does not count;
    /// records written before the per-function policy are fast ones and keep their key).
    static func key(url: URL, function: String, units: MLComputeUnits) -> String {
        let values = try? url.resourceValues(forKeys: [.contentModificationDateKey])
        let modified = values?.contentModificationDate?.timeIntervalSince1970 ?? 0
        let specialization = CoreMLSpecialization.policy(units: units)
        return ([url.standardizedFileURL.path, String(Int(modified)), function, String(units.rawValue),
                 ProcessInfo.processInfo.operatingSystemVersionString]
                + (specialization == .fastPrediction ? [] : [specialization.rawValue])).joined(separator: "|")
    }

    func contains(url: URL, function: String, units: MLComputeUnits) -> Bool {
        let key = Self.key(url: url, function: function, units: units)
        return keys.withLock { $0.contains(key) }
    }

    func record(url: URL, function: String, units: MLComputeUnits) {
        let key = Self.key(url: url, function: function, units: units)
        let snapshot: [String]? = keys.withLock { keys in
            guard keys.insert(key).inserted else { return nil }
            return keys.sorted()
        }
        if let snapshot, let data = try? JSONEncoder().encode(snapshot) { try? data.write(to: file, options: .atomic) }
    }
}

/// Declared IO of one function: multi-array inputs and outputs with their shapes and element types.
struct FunctionSpec: Sendable, Hashable {
    enum Scalar: Sendable, Hashable {
        case float16, float32, int32, other(Int)

        init(_ type: MLMultiArrayDataType) {
            switch type {
            case .float16: self = .float16
            case .float32: self = .float32
            case .int32: self = .int32
            default: self = .other(type.rawValue)
            }
        }

        var coreML: MLMultiArrayDataType {
            switch self {
            case .float16: .float16
            case .float32: .float32
            case .int32: .int32
            case .other(let raw): MLMultiArrayDataType(rawValue: raw) ?? .float32
            }
        }
    }

    struct Array: Sendable, Hashable {
        var shape: [Int]
        var scalar: Scalar
    }

    var inputs: [String: Array]
    var outputs: [String: Array]

    init(inputs: [String: Array], outputs: [String: Array]) {
        self.inputs = inputs
        self.outputs = outputs
    }

    init(_ description: MLModelDescription) {
        func arrays(_ features: [String: MLFeatureDescription]) -> [String: Array] {
            features.compactMapValues { feature in
                feature.multiArrayConstraint.map { Array(shape: $0.shape.map(\.intValue), scalar: Scalar($0.dataType)) }
            }
        }
        inputs = arrays(description.inputDescriptionsByName)
        outputs = arrays(description.outputDescriptionsByName)
    }

    /// Checks an input against the declaration (rank, static dims) and returns the declared element type.
    func validate(_ name: String, shape: [Int], model: String) throws -> Scalar {
        guard let declared = inputs[name] else {
            throw SorokaError.invalidModel("\(model): no multi-array input '\(name)' (has \(inputs.keys.sorted()))")
        }
        guard declared.shape.count == shape.count else {
            throw SorokaError.invalidModel("input '\(name)': rank \(shape.count), model expects \(declared.shape)")
        }
        for (dim, (want, got)) in zip(declared.shape, shape).enumerated() where want > 0 && want != got {
            throw SorokaError.invalidModel("input '\(name)' dim \(dim): \(got), model expects \(want)")
        }
        switch declared.scalar {
        case .float16, .float32, .int32: return declared.scalar
        case .other(let raw): throw SorokaError.unsupported("input '\(name)' data type \(raw)")
        }
    }
}

/// Preallocated inputs (behind a fixed feature provider) and output backings for one function and input shape set.
/// Used under the runner's gate only.
final class IOBuffers: @unchecked Sendable {
    let arrays: [String: MLMultiArray]
    let provider: MLFeatureProvider
    let options = MLPredictionOptions()

    init(spec: FunctionSpec, shapes: [String: [Int]], model: String) throws {
        var arrays: [String: MLMultiArray] = [:]
        for (name, shape) in shapes {
            let scalar = try spec.validate(name, shape: shape, model: model)
            arrays[name] = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: scalar.coreML)
        }
        self.arrays = arrays
        provider = try MLDictionaryFeatureProvider(dictionary: arrays.mapValues { MLFeatureValue(multiArray: $0) })
        // Static outputs get backings; outputs with dynamic dims are allocated by Core ML.
        var backings: [String: Any] = [:]
        for (name, output) in spec.outputs where output.shape.allSatisfy({ $0 > 0 }) {
            backings[name] = try MLMultiArray(shape: output.shape.map { NSNumber(value: $0) }, dataType: output.scalar.coreML)
        }
        options.outputBackings = backings
    }

    /// Writes Float32 values into the input array, converted to its element type.
    func write(_ name: String, _ values: [Float]) throws {
        guard let array = arrays[name] else { throw SorokaError.invalidModel("unexpected input '\(name)'") }
        precondition(array.count == values.count)
        CoreMLBuffers.write(values[...], into: array)
    }

    /// Runs `model` on the preallocated inputs and returns `output` as Float32 + shape.
    func predict(_ model: LoadedModel, output: String) async throws -> (values: [Float], shape: [Int]) {
        let result = try await model.model.prediction(from: provider, options: options)
        guard let array = result.featureValue(for: output)?.multiArrayValue else {
            throw SorokaError.invalidModel("missing output '\(output)'")
        }
        return (CoreMLRunner.floats(from: array), array.shape.map(\.intValue))
    }
}

/// Strided → contiguous Float copy (`strides` in elements) for `CoreMLRunner.floats(from:)`. Contiguous inputs take
/// one pass.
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
