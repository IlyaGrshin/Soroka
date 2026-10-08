import CoreAI
import Foundation
import SorokaCore
import Synchronization
import SorokaMetrics

/// Owns one specialized Core AI function and runs it on Float32 tensors.
/// Specialization is cached by `AIModelCache`; loading from the cache is what sits on the critical path.
/// Neural-Engine runners prefer an ahead-of-time compiled `<name>.<arch>.aimodelc` next to the asset (`AOTModel`):
/// the first launch then takes ~1 s instead of minutes of on-device specialization.
///
/// Outputs are written into preallocated `NDArray`s reused per input shape: on ANE/GPU, letting the runtime
/// allocate outputs leaks ~18 KB of IOSurface per call (macOS 27.0) and aborts the process after ~10k calls.
/// Callers should bucket dynamic dimensions so the set of shapes stays small.
///
/// `run` calls are serialized by the runner (`AsyncGate`: overlapping calls into one ANE model can hang in Core AI),
/// so every engine on a runner shares one queue, and a call never finds its shape's buffers checked out by another
/// (which would send it down the leaking runtime-allocated path). Engines get runners from `shared(…)`: one runner
/// per asset and load options for as long as any engine holds it.
@available(macOS 27, *)
public actor CoreAIRunner: ModelRunner {
    public nonisolated let url: URL
    public nonisolated let functionName: String
    /// Primary function (replaced once when a CPU bridge hands over to the Neural Engine).
    private var function: InferenceFunction
    /// All functions of the asset (multi-function assets, e.g. static-shape buckets `main_s5` … `main_s30`).
    private var functions: [String: InferenceFunction]
    /// Descriptor of the primary function and the loaded function names (identical on every compute unit).
    private nonisolated let primaryDescriptor: InferenceFunctionDescriptor
    public nonisolated let functionNames: [String]
    public nonisolated let loadMilliseconds: Double
    /// AOT `.aimodelc` / JIT cache hit / on-device specialization (of the first model served).
    public nonisolated let loadSource: ModelLoadSource
    /// True while a Neural-Engine runner is serving from its CPU bridge (see `init(…cpuBridgeAfter:)`).
    public private(set) var isBridgedOnCPU = false
    /// Output buffers keyed by input-shape signature. A set is checked out for the duration of a `run`; runs are
    /// serialized by `gate`, so a call never finds its set missing because another call holds it.
    private var outputCache: [String: [String: NDArray]] = [:]
    /// One `run` at a time; a cancelled waiter leaves the queue and throws `CancellationError`.
    private nonisolated let gate = AsyncGate()

    /// - Parameters:
    ///   - only: load just these functions (each specialization option set compiles what it loads).
    ///   - cpuBridgeAfter: Neural-Engine runners only. If the ANE model is not ready within this time (first launch:
    ///     the ANE compiler service needs ~1 min for GigaAM even from an `.aimodelc`), serve from a CPU specialization
    ///     of the same asset (GigaAM rnnt pal6: 4.2 s cold, 6 ms cached) and switch to the ANE when it is ready.
    ///     CPU outputs differ from ANE ones at fp16 noise level (GigaAM encoder: max |Δ| 0.19 on values up to 9).
    public init(url: URL, functionName: String = "main", computeUnit: ComputeUnitKind? = nil,
                expectFrequentReshapes: Bool = false, only: Set<String>? = nil,
                cpuBridgeAfter: Duration? = nil) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else { throw SorokaError.modelNotFound(url.path) }
        var options = computeUnit.map { SpecializationOptions(preferredComputeUnitKind: $0) } ?? .default
        options.expectFrequentReshapes = expectFrequentReshapes
        let start = Timestamp.now()
        let load = ModelLoadEvents.makeLoad(url: url, unit: computeUnit.map { String(describing: $0) } ?? "default")
        ModelLoadEvents.emit(load, .started)
        var pendingANE: Task<(functions: [String: InferenceFunction], source: ModelLoadSource), any Error>?
        let functions: [String: InferenceFunction]
        let source: ModelLoadSource
        let function: InferenceFunction
        do {
            if let bridge = cpuBridgeAfter, computeUnit == .neuralEngine {
                let ane = Task { [options] in try await Self.loadFunctions(url: url, options: options, only: only) }
                if let ready = try await Self.result(of: ane, within: bridge) {
                    (functions, source) = ready
                } else {
                    var cpu = SpecializationOptions(preferredComputeUnitKind: .cpu)
                    cpu.expectFrequentReshapes = expectFrequentReshapes
                    (functions, source) = try await Self.loadFunctions(url: url, options: cpu, only: only)
                    pendingANE = ane
                    PerfRecorder.shared.record("model.cpu_bridge", 1)
                }
            } else {
                (functions, source) = try await Self.loadFunctions(url: url, options: options, only: only)
            }
            guard let primary = functions[functionName] ?? functions.sorted(by: { $0.key < $1.key }).first?.value else {
                throw SorokaError.invalidModel("\(url.lastPathComponent) has no loadable functions")
            }
            function = primary
        } catch {
            ModelLoadEvents.emit(load, .failed(String(describing: error)))
            throw error
        }
        self.url = url
        self.functionName = function.descriptor.name
        self.function = function
        self.functions = functions
        self.primaryDescriptor = function.descriptor
        self.functionNames = functions.keys.sorted()
        self.loadSource = source
        self.loadMilliseconds = start.milliseconds(to: .now())
        PerfRecorder.shared.record(.modelLoad, loadMilliseconds)
        DevProbe.modelLoaded(url.lastPathComponent, computeUnit: computeUnit.map { String(describing: $0) } ?? "default",
                             source: source.rawValue + (pendingANE != nil ? "+cpuBridge" : ""), milliseconds: loadMilliseconds)
        if let pendingANE {
            isBridgedOnCPU = true
            ModelLoadEvents.emit(load, .cpuBridged)
            Task { await self.handOver(to: pendingANE, since: start, load: load) }
        } else {
            ModelLoadEvents.emit(load, .ready(source: source, milliseconds: loadMilliseconds))
        }
    }

    /// Waits for the background ANE load and switches to it (stays on CPU if it fails).
    private func handOver(to task: Task<(functions: [String: InferenceFunction], source: ModelLoadSource), any Error>,
                          since start: Timestamp, load: ModelLoad) async {
        do {
            let (ane, source) = try await task.value
            guard let primary = ane[functionName] else {
                ModelLoadEvents.emit(load, .ready(source: loadSource, milliseconds: start.milliseconds(to: .now())))
                return
            }
            functions = ane
            function = primary
            outputCache = [:]
            isBridgedOnCPU = false
            PerfRecorder.shared.record("model.ane_ready_ms", start.milliseconds(to: .now()))
            DevProbe.modelLoaded(url.lastPathComponent, computeUnit: "neuralEngine", source: "aneReady",
                                 milliseconds: start.milliseconds(to: .now()))
            ModelLoadEvents.emit(load, .ready(source: source, milliseconds: start.milliseconds(to: .now())))
        } catch {
            PerfRecorder.shared.record("model.ane_bridge_failed", 1)
            // Keeps serving from the CPU: usable, so the load is over for the user.
            ModelLoadEvents.emit(load, .ready(source: loadSource, milliseconds: start.milliseconds(to: .now())))
        }
    }

    /// `task`'s value if it finishes within `timeout`, else nil (the task keeps running).
    static func result<T: Sendable>(of task: Task<T, any Error>, within timeout: Duration) async throws -> T? {
        let state = Mutex<CheckedContinuation<T?, any Error>?>(nil)
        return try await withCheckedThrowingContinuation { continuation in
            state.withLock { $0 = continuation }
            Task {
                let result = await task.result
                state.withLock { pending in
                    pending?.resume(with: result.map { Optional($0) })
                    pending = nil
                }
            }
            Task {
                try? await Task.sleep(for: timeout)
                state.withLock { pending in
                    pending?.resume(returning: nil)
                    pending = nil
                }
            }
        }
    }

    /// Specialization writes 2–5 GB into `$TMPDIR/TemporaryItems/NSIRD_<process>_*`; a crashed or killed process
    /// leaves it behind. Once per process, remove this process name's leftovers older than an hour
    /// (younger ones may belong to a concurrent run of the same binary).
    static let sweepStaleSpecializationTemps: Void = {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appending(path: "TemporaryItems")
        let prefix = "NSIRD_\(ProcessInfo.processInfo.processName)_"
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey]) else { return }
        let cutoff = Date.now.addingTimeInterval(-3600)
        for item in items where item.lastPathComponent.hasPrefix(prefix) {
            let modified = (try? item.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .now
            if modified < cutoff { try? fm.removeItem(at: item) }
        }
    }()

    /// Loads functions for `url` + `options`: from the AOT `.aimodelc` next to the asset when it fits this device
    /// (see `AOTModel`), else from the JIT specialization cache, else specializes on device. Any failure of the
    /// AOT path falls back to JIT. Concurrent loads of the same asset/options are serialized (`SpecializationGate`).
    static func loadFunctions(url: URL, options: SpecializationOptions,
                              only: Set<String>?) async throws -> (functions: [String: InferenceFunction], source: ModelLoadSource) {
        _ = sweepStaleSpecializationTemps
        let debug = ProcessInfo.processInfo.environment["SOROKA_DEBUG"] != nil
        return try await SpecializationGate.shared.serialized(.init(path: url.path, options: options)) {
            if let compiled = AOTModel.compiledURL(for: url, options: options),
               let hash = AOTModel.sourceHash(ofCompiled: compiled) {
                let guardFile = AOTModel.CrashGuard(directory: AOTModel.CrashGuard.defaultDirectory)
                guardFile.begin(compiled, hash: hash)
                defer { guardFile.end(compiled, hash: hash) }
                do {
                    let (functions, cached) = try await specializeOrLoad(url: compiled, options: options, only: only)
                    PerfRecorder.shared.record("model.aot", 1)
                    return (functions, cached ? .aotCache : .aot)
                } catch {
                    // E.g. incompatibleCompiledAssetArchitecture, an OS that cannot run it, a damaged bundle.
                    if debug { print("AOT load failed, falling back to JIT:", String(reflecting: error)) }
                    PerfRecorder.shared.record("model.aot_fallback", 1)
                }
            }
            let (functions, cached) = try await specializeOrLoad(url: url, options: options, only: only)
            return (functions, cached ? .cache : .jit)
        }
    }

    /// Loads `url` (`.aimodel` or `.aimodelc`) from the specialization cache, or specializes it.
    /// A stale/corrupted cache entry (e.g. partially purged) fails to load: it is dropped and the asset re-specialized.
    /// Returns whether the functions came from an existing cache entry.
    static func specializeOrLoad(url: URL, options: SpecializationOptions,
                                 only: Set<String>?) async throws -> ([String: InferenceFunction], Bool) {
        let persistent = ProcessInfo.processInfo.environment["SOROKA_CACHE_POLICY"] == "persistent"
        func loadAll(_ model: AIModel) throws -> [String: InferenceFunction] {
            var functions: [String: InferenceFunction] = [:]
            for name in model.functionNames where only?.contains(name) ?? true {
                if let f = try model.loadFunction(named: name) { functions[name] = f }
            }
            return functions
        }
        // Default policy: entries are purged under storage pressure or when the source asset changes.
        let policy: AIModelCache.Policy = persistent ? .persistent : .default
        let debug = ProcessInfo.processInfo.environment["SOROKA_DEBUG"] != nil
        // Try the cache in a scope of its own so the cached model is released before a purge
        // (purging while the asset is referenced fails with "assets still in use").
        var cachedLoadFailed = false
        do {
            if let cached = try AIModelCache.default.model(for: url, options: options) {
                do {
                    return (try loadAll(cached), true)
                } catch {
                    if debug { print("cached load failed:", String(reflecting: error)) }
                    cachedLoadFailed = true
                }
            }
        } catch {
            if debug { print("cache lookup failed:", String(reflecting: error)) }
        }
        if cachedLoadFailed {
            // A stale/corrupted entry (e.g. its compiled artifacts were purged): drop it and re-specialize.
            do {
                try AIModelCache.default.deleteEntry(for: url, options: options)
            } catch {
                if debug { print("deleteEntry failed:", String(reflecting: error)) }
                try? AIModelCache.default.deleteEntries(for: url)
            }
            PerfRecorder.shared.record("model.cache_recovered", 1)
        }
        let model: AIModel
        do {
            model = try await AIModel.specialize(contentsOf: url, options: options, cachePolicy: policy)
        } catch {
            if debug { print("specialize failed:", String(reflecting: error)) }
            throw error
        }
        if debug { print("specialized \(url.lastPathComponent); functions:", model.functionNames) }
        return (try loadAll(model), false)
    }

    /// Specializes (or imports the AOT `.aimodelc` of) each model in the background, one at a time, so that later
    /// `CoreAIRunner(url:…)` calls with the same compute unit are cache hits. Call at app start for models that are
    /// not needed immediately (e.g. the other caption language, diarization). A runner created while its model is
    /// still being prewarmed waits for that work instead of specializing the asset a second time.
    /// Missing files are skipped; errors are only counted (`model.prewarm_failed`).
    @discardableResult
    public static func prewarm(_ requests: [ModelPrewarmRequest],
                               priority: TaskPriority = .utility) -> Task<Void, Never> {
        // Queued now, so a progress UI sees the whole batch (they run one at a time).
        let loads = requests.filter { FileManager.default.fileExists(atPath: $0.url.path) }.map { request in
            (request, ModelLoadEvents.makeLoad(url: request.url, unit: request.computeUnit.map { String(describing: $0) } ?? "default"))
        }
        for (_, load) in loads { ModelLoadEvents.emit(load, .queued) }
        return Task.detached(priority: priority) {
            for (request, load) in loads {
                let start = Timestamp.now()
                ModelLoadEvents.emit(load, .started)
                do {
                    let (_, source) = try await loadFunctions(url: request.url, options: request.options, only: request.only)
                    ModelLoadEvents.emit(load, .ready(source: source, milliseconds: start.milliseconds(to: .now())))
                    PerfRecorder.shared.record("model.prewarm_ms", start.milliseconds(to: .now()))
                    if ProcessInfo.processInfo.environment["SOROKA_DEBUG"] != nil {
                        print("prewarmed \(request.url.lastPathComponent) (\(source.rawValue)) in \(Int(start.milliseconds(to: .now()))) ms")
                    }
                } catch {
                    ModelLoadEvents.emit(load, .failed(String(describing: error)))
                    PerfRecorder.shared.record("model.prewarm_failed", 1)
                }
            }
        }
    }

    /// Prewarms several assets with the same compute unit (all functions).
    @discardableResult
    public static func prewarm(urls: [URL], computeUnit: ComputeUnit?,
                               priority: TaskPriority = .utility) -> Task<Void, Never> {
        prewarm(urls.map { ModelPrewarmRequest(url: $0, computeUnit: computeUnit) }, priority: priority)
    }

    /// Declared shape of an input of the primary function (dynamic dims are ≤ 0).
    public nonisolated func inputShape(_ name: String) -> [Int]? {
        guard case .ndArray(let d)? = primaryDescriptor.inputDescriptor(of: name) else { return nil }
        return d.shape
    }
    public nonisolated var inputNames: [String] { primaryDescriptor.inputNames }
    public nonisolated var outputNames: [String] { primaryDescriptor.outputNames }

    /// Runs the function with Float32 inputs and returns the requested output as Float32 + shape.
    public func run(inputs: [String: (values: [Float], shape: [Int])], output: String,
                    function name: String?) async throws -> (values: [Float], shape: [Int]) {
        try await gate.acquire()
        defer { gate.release() }
        guard let function = name.map({ functions[$0] }) ?? self.function else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has no function '\(name ?? "")'")
        }
        var arrays: [String: NDArray] = [:]
        for (name, input) in inputs {
            guard input.values.count == input.shape.reduce(1, *) else {
                throw SorokaError.invalidModel("input '\(name)': \(input.values.count) values for shape \(input.shape)")
            }
            arrays[name] = try makeInput(name, values: input.values, shape: input.shape, function: function)
        }
        let key = function.descriptor.name + "|" + inputs.keys.sorted().map { "\($0)=\(inputs[$0]!.shape)" }.joined(separator: ";")

        if var buffer = outputCache.removeValue(forKey: key)?[output] {
            // Only the requested output is preallocated (our assets have one output per function).
            defer { outputCache[key] = [output: buffer] } // also after a failed call: the buffer is still good
            var views = InferenceFunction.MutableViews()
            views.insert(&buffer, for: output)
            _ = try await function.run(inputs: arrays, outputViews: views)
            return (Self.floats(from: buffer), buffer.shape)
        }
        // First call with this shape: let the runtime allocate, then keep same-shaped buffers for reuse.
        var outputs = try await function.run(inputs: arrays)
        var buffers: [String: NDArray] = [:]
        var result: (values: [Float], shape: [Int])?
        for name in function.descriptor.outputNames {
            guard let value = outputs.remove(name), let array = value.ndArray else { continue }
            if name == output { result = (Self.floats(from: array), array.shape) }
            buffers[name] = NDArray(shape: array.shape, scalarType: array.scalarType)
        }
        outputCache[key] = buffers
        guard let result else { throw SorokaError.invalidModel("missing output '\(output)'") }
        return result
    }

    /// Runs a function and returns several outputs. Outputs are runtime-allocated, so use this only on
    /// `cpuOnly` runners (no IOSurface leak on CPU), e.g. small step-wise decoder/joint functions.
    public func runMany(_ name: String, inputs: [String: (values: [Float], shape: [Int])],
                        outputs wanted: [String]) async throws -> [String: [Float]] {
        guard let function = functions[name] else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has no function '\(name)'")
        }
        var arrays: [String: NDArray] = [:]
        for (input, value) in inputs {
            arrays[input] = try makeInput(input, values: value.values, shape: value.shape, function: function)
        }
        var outputs = try await function.run(inputs: arrays)
        var result: [String: [Float]] = [:]
        for output in wanted {
            guard let array = outputs.remove(output)?.ndArray else { throw SorokaError.invalidModel("missing output '\(output)'") }
            result[output] = Self.floats(from: array)
        }
        return result
    }

    /// Hot-path call with ready-made `NDArray` inputs; returns raw output arrays (no conversion), so outputs of one
    /// step can be fed straight into the next. Inputs are validated against the descriptor on the first call only.
    /// Outputs are runtime-allocated: use on `cpuOnly` runners.
    public func call(_ name: String, _ inputs: [String: NDArray], outputs wanted: [String]) async throws -> [NDArray] {
        guard let function = functions[name] else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has no function '\(name)'")
        }
        if !validated.contains(name) {
            for (input, array) in inputs {
                guard case .ndArray(let declared)? = function.descriptor.inputDescriptor(of: input),
                      declared.scalarType == array.scalarType, declared.rank == array.shape.count,
                      zip(declared.shape, array.shape).allSatisfy({ $0 <= 0 || $0 == $1 }) else {
                    throw SorokaError.invalidModel("\(name): input '\(input)' \(array.scalarType) \(array.shape) does not match the model")
                }
            }
            validated.insert(name)
        }
        var outputs = try await function.run(inputs: inputs)
        return try wanted.map { output in
            guard let array = outputs.remove(output)?.ndArray else { throw SorokaError.invalidModel("missing output '\(output)'") }
            return array
        }
    }

    private var validated: Set<String> = []

    /// Builds an input exactly as the function declares it. A dtype/rank/range mismatch makes CoreAIRuntime
    /// abort the process (assertion, no error), so it is validated here and reported as a thrown error.
    private nonisolated func makeInput(_ name: String, values: [Float], shape: [Int],
                                       function: InferenceFunction) throws -> NDArray {
        guard case .ndArray(let declared)? = function.descriptor.inputDescriptor(of: name) else {
            throw SorokaError.invalidModel("\(url.lastPathComponent): no ndarray input '\(name)' (has \(inputNames))")
        }
        guard declared.rank == shape.count else {
            throw SorokaError.invalidModel("input '\(name)': rank \(shape.count), model expects \(declared.shape)")
        }
        for (dim, (want, got)) in zip(declared.shape, shape).enumerated() where want > 0 && want != got {
            throw SorokaError.invalidModel("input '\(name)' dim \(dim): \(got), model expects \(want)")
        }
        switch declared.scalarType {
        case .float32: return NDArray.copying(values, shape: shape, scalarType: .float32)
        case .float16: return NDArray.copying(values.map(Float16.init), shape: shape, scalarType: .float16)
        case .int32: return NDArray.copying(values.map { Int32($0) }, shape: shape, scalarType: .int32)
        default: throw SorokaError.unsupported("input '\(name)' scalar type \(declared.scalarType)")
        }
    }

    /// Float32 copy of an output in logical (row-major) order. Runtime-allocated ANE outputs can be strided (rows padded
    /// for alignment, e.g. Parakeet's [1, 640, 77] window): reading them as contiguous scrambles every row after the first.
    public static func floats(from array: NDArray) -> [Float] {
        switch array.scalarType {
        case .float32:
            return array.view(as: Float.self).withUnsafePointer { pointer, shape, strides in
                gather(pointer, shape: (0..<shape.count).map { shape[$0] }, strides: (0..<strides.count).map { strides[$0] }) { $0 }
            }
        case .float16:
            return array.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
                gather(pointer, shape: (0..<shape.count).map { shape[$0] }, strides: (0..<strides.count).map { strides[$0] }) { Float($0) }
            }
        default:
            preconditionFailure("Unsupported output scalar type \(array.scalarType)")
        }
    }

    /// Strided → contiguous copy (`strides` in elements). Contiguous inputs take one pass over the buffer.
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

    /// `AIModel.deviceArchitectureName` (AOT add-ons).
    public static var deviceArchitectureName: String { AIModel.deviceArchitectureName }
}

@available(macOS 27, *)
extension ComputeUnit {
    /// The Core AI compute unit.
    public var coreAI: ComputeUnitKind {
        switch self {
        case .cpu: .cpu
        case .gpu: .gpu
        case .neuralEngine: .neuralEngine
        }
    }
}
