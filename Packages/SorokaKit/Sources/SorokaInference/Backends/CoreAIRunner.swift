import CoreAI
import Foundation
import SorokaCore
import SorokaMetrics

/// Owns one specialized Core AI function and runs it on Float32 tensors.
/// Specialization is cached by `AIModelCache`; loading from the cache is what sits on the critical path.
///
/// Outputs are written into preallocated `NDArray`s reused per input shape: on ANE/GPU, letting the runtime
/// allocate outputs leaks ~18 KB of IOSurface per call (macOS 27.0) and aborts the process after ~10k calls.
/// Callers should bucket dynamic dimensions so the set of shapes stays small.
public actor CoreAIRunner {
    public let url: URL
    public let functionName: String
    private let function: InferenceFunction
    /// All functions of the asset (multi-function assets, e.g. static-shape buckets `main_s5` … `main_s30`).
    private let functions: [String: InferenceFunction]
    public let loadMilliseconds: Double
    /// Output buffers keyed by input-shape signature. A set is checked out for the duration of a call,
    /// so re-entrant calls on the actor never share buffers.
    private var outputCache: [String: [String: NDArray]] = [:]

    /// - Parameter only: load just these functions (each specialization option set compiles what it loads).
    public init(url: URL, functionName: String = "main", computeUnit: ComputeUnitKind? = nil,
                expectFrequentReshapes: Bool = false, only: Set<String>? = nil) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else { throw SorokaError.modelNotFound(url.path) }
        var options = computeUnit.map { SpecializationOptions(preferredComputeUnitKind: $0) } ?? .default
        options.expectFrequentReshapes = expectFrequentReshapes
        let start = Timestamp.now()
        let functions = try await Self.loadFunctions(url: url, options: options, only: only)
        guard let function = functions[functionName] ?? functions.sorted(by: { $0.key < $1.key }).first?.value else {
            throw SorokaError.invalidModel("\(url.lastPathComponent) has no loadable functions")
        }
        self.url = url
        self.functionName = function.descriptor.name
        self.function = function
        self.functions = functions
        self.loadMilliseconds = start.milliseconds(to: .now())
        PerfRecorder.shared.record(.modelLoad, loadMilliseconds)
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

    /// Loads functions from the specialization cache, or specializes the asset.
    /// A stale/corrupted cache entry (e.g. partially purged) fails to load: it is dropped and the asset re-specialized.
    static func loadFunctions(url: URL, options: SpecializationOptions,
                              only: Set<String>?) async throws -> [String: InferenceFunction] {
        _ = sweepStaleSpecializationTemps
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
                    return try loadAll(cached)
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
        if debug { print("specialized; functions:", model.functionNames) }
        return try loadAll(model)
    }

    public nonisolated var functionNames: [String] { functions.keys.sorted() }

    /// Declared shape of an input of the primary function (dynamic dims are ≤ 0).
    public nonisolated func inputShape(_ name: String) -> [Int]? {
        guard case .ndArray(let d)? = function.descriptor.inputDescriptor(of: name) else { return nil }
        return d.shape
    }
    public nonisolated var inputNames: [String] { function.descriptor.inputNames }
    public nonisolated var outputNames: [String] { function.descriptor.outputNames }

    /// Runs the function with Float32 inputs and returns the requested output as Float32 + shape.
    public func run(inputs: [String: (values: [Float], shape: [Int])], output: String,
                    function name: String? = nil) async throws -> (values: [Float], shape: [Int]) {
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
            var views = InferenceFunction.MutableViews()
            views.insert(&buffer, for: output)
            _ = try await function.run(inputs: arrays, outputViews: views)
            let result = (Self.floats(from: buffer), buffer.shape)
            outputCache[key] = [output: buffer]
            return result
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

    static func floats(from array: NDArray) -> [Float] {
        let count = array.shape.reduce(1, *)
        switch array.scalarType {
        case .float32:
            return array.view(as: Float.self).withUnsafePointer { pointer, _, _ in
                Array(UnsafeBufferPointer(start: pointer, count: count))
            }
        case .float16:
            return array.view(as: Float16.self).withUnsafePointer { pointer, _, _ in
                UnsafeBufferPointer(start: pointer, count: count).map(Float.init)
            }
        default:
            preconditionFailure("Unsupported output scalar type \(array.scalarType)")
        }
    }
}
