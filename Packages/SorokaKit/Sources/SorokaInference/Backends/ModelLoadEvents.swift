import Foundation
import os
import Synchronization

/// Model loads in the system log (and so in the support report): asset and function names, compute units, times and
/// Core ML's errors with the home folder shortened to `~`. Never text or audio.
let modelsLog = Logger(subsystem: "com.grshn.soroka", category: "models")

/// One model load by `CoreMLRunner` (a runner's init or a prewarm request): the asset and its compute unit.
public struct ModelLoad: Sendable, Hashable, Identifiable {
    /// Unique per load in this process.
    public let id: UInt64
    public let url: URL
    /// `ComputeUnit` description ("neuralEngine", "cpu", "gpu") or "default".
    public let unit: String

    public init(id: UInt64, url: URL, unit: String) {
        self.id = id
        self.url = url
        self.unit = unit
    }

    /// Asset file name, e.g. `gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc`.
    public var file: String { url.lastPathComponent }
}

/// Lifecycle of a `ModelLoad`. A load goes `queued?` → `started` → `cpuBridged?` → `ready` | `failed`.
public struct ModelLoadEvent: Sendable, Equatable {
    public enum Kind: Sendable, Equatable {
        /// Waiting behind other prewarm requests (`CoreMLRunner.prewarm`).
        case queued
        /// Loading: from the cache (ms), or compiling for the Neural Engine (seconds to minutes).
        case started
        /// A Neural-Engine runner serves from its CPU model while the ANE model is still being prepared.
        case cpuBridged
        /// Ready on its compute unit (for a bridged runner: the ANE took over). `milliseconds` since `started`.
        case ready(source: ModelLoadSource, milliseconds: Double)
        case failed(String)
    }

    public let load: ModelLoad
    public let kind: Kind
    public let date: Date

    public init(load: ModelLoad, kind: Kind, date: Date = .now) {
        self.load = load
        self.kind = kind
        self.date = date
    }

    public var isFinal: Bool {
        switch kind {
        case .ready, .failed: true
        case .queued, .started, .cpuBridged: false
        }
    }
}

/// Process-wide feed of model loads (`CoreMLRunner` emits, the app shows «Готовлю модели…» with progress).
/// Every subscriber first receives the latest event of each load still in progress, then live events.
public enum ModelLoadEvents {
    private struct State {
        var nextLoad: UInt64 = 1
        var nextSubscriber = 0
        var subscribers: [Int: AsyncStream<ModelLoadEvent>.Continuation] = [:]
        /// Latest event of each unfinished load (replayed to new subscribers).
        var active: [UInt64: ModelLoadEvent] = [:]
    }

    private static let state = Mutex(State())

    /// Live events; ends when the consuming task is cancelled.
    public static func stream() -> AsyncStream<ModelLoadEvent> {
        let (stream, continuation) = AsyncStream<ModelLoadEvent>.makeStream(bufferingPolicy: .unbounded)
        let id = state.withLock { state in
            let id = state.nextSubscriber
            state.nextSubscriber += 1
            state.subscribers[id] = continuation
            for event in state.active.values.sorted(by: { $0.load.id < $1.load.id }) { continuation.yield(event) }
            return id
        }
        continuation.onTermination = { _ in _ = state.withLock { $0.subscribers.removeValue(forKey: id) } }
        return stream
    }

    /// Loads that have not finished yet (latest event of each).
    public static var inProgress: [ModelLoadEvent] {
        state.withLock { $0.active.values.sorted { $0.load.id < $1.load.id } }
    }

    /// A new load of `url` on `unit` (no event yet).
    public static func makeLoad(url: URL, unit: String) -> ModelLoad {
        state.withLock { state in
            defer { state.nextLoad += 1 }
            return ModelLoad(id: state.nextLoad, url: url, unit: unit)
        }
    }

    public static func emit(_ load: ModelLoad, _ kind: ModelLoadEvent.Kind) {
        let event = ModelLoadEvent(load: load, kind: kind)
        let name = "\(load.file) on \(load.unit) #\(load.id)"
        switch kind {
        case .queued: modelsLog.info("\(name, privacy: .public): queued")
        case .started: modelsLog.info("\(name, privacy: .public): started")
        case .cpuBridged: modelsLog.info("\(name, privacy: .public): serving from the CPU while the Neural Engine compiles")
        case .ready(let source, let milliseconds):
            modelsLog.info("\(name, privacy: .public): ready (\(source.rawValue, privacy: .public)) in \(Int(milliseconds)) ms")
        case .failed(let reason):
            modelsLog.error("\(name, privacy: .public): failed: \(loggable(reason), privacy: .public)")
        }
        state.withLock { state in
            if event.isFinal { state.active[load.id] = nil } else { state.active[load.id] = event }
            for continuation in state.subscribers.values { continuation.yield(event) }
        }
    }
}

/// How a runner's model was obtained.
public enum ModelLoadSource: String, Sendable {
    /// Loaded from Core ML's compiled-program cache (every function within about a second).
    case cache
    /// Compiled now (first launch, a new model or an OS update: seconds to a minute or more for ANE assets).
    case jit
}

/// One model to load ahead of use (`CoreMLRunner.prewarm`), so Core ML compiles and caches it.
public struct ModelPrewarmRequest: Sendable, Hashable {
    public var url: URL
    public var computeUnit: ComputeUnit?
    /// Functions to load (nil = all). The loaded functions are released afterwards.
    public var only: Set<String>?

    public init(url: URL, computeUnit: ComputeUnit?, only: Set<String>? = nil) {
        self.url = url
        self.computeUnit = computeUnit
        self.only = only
    }
}

extension ModelLoadEvents {
    /// `text` with the home folder as `~` (Core ML's errors carry model paths, and the path carries the user name).
    static func loggable(_ text: String) -> String {
        text.replacingOccurrences(of: NSHomeDirectory(), with: "~")
    }
}
