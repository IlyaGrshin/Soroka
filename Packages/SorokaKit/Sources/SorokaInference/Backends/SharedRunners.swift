import Foundation
import Synchronization

extension CoreMLRunner {
    private static let registry = SharedRunnerRegistry<CoreMLRunner>()

    /// Model files were replaced at the same paths (a pack update): later `shared(url:…)` requests load the new files
    /// instead of reusing a runner loaded from the old ones. Engines keep the runners they hold until they are dropped,
    /// so call this between sessions, then rebuild the engines.
    public static func forgetShared() { registry.removeAll() }

    /// A runner for these load parameters, shared by every engine that asks while one holds it: engines of the same
    /// model (a recognizer restarted while the old one still runs) keep one copy in memory and one `run` queue on the ANE.
    /// Concurrent requests share one load; a failed load is retried by the next request. The registry holds runners
    /// weakly: the last engine to drop a runner unloads it.
    public static func shared(url: URL, computeUnit: ComputeUnit? = nil, only: Set<String>? = nil,
                              cpuBridge: Bool = false) async throws -> CoreMLRunner {
        let key = SharedRunnerKey(path: url.standardizedFileURL.path,
                                  computeUnit: computeUnit.map { String(describing: $0) } ?? "default",
                                  only: only?.sorted() ?? [], cpuBridge: cpuBridge)
        return try await registry.runner(for: key) {
            try await CoreMLRunner(url: url, computeUnit: computeUnit, only: only, cpuBridge: cpuBridge)
        }
    }
}

struct SharedRunnerKey: Hashable {
    // periphery:ignore - read through Hashable
    let path: String
    // periphery:ignore - read through Hashable
    let computeUnit: String
    // periphery:ignore - read through Hashable
    let only: [String]
    // periphery:ignore - read through Hashable
    let cpuBridge: Bool
}

/// Weak registry of loaded runners by load parameters: concurrent requests share one load, a failed load is retried
/// by the next request, the last holder to drop a runner unloads it.
final class SharedRunnerRegistry<Runner: AnyObject & Sendable>: Sendable {
    private struct WeakRunner {
        weak var runner: Runner?
    }

    private enum Slot {
        case loading(Task<Runner, any Error>)
        case loaded(WeakRunner)
    }

    private enum Lookup {
        case loading(Task<Runner, any Error>)
        case ready(Runner)
    }

    private let slots = Mutex<[SharedRunnerKey: Slot]>([:])

    /// Forgets every runner and pending load: the next request loads anew. Holders keep the runners they have (and a
    /// pending load still completes for its waiters), they are just no longer handed out.
    func removeAll() { slots.withLock { $0.removeAll() } }

    func runner(for key: SharedRunnerKey, load: @escaping @Sendable () async throws -> Runner) async throws -> Runner {
        let slot = slots.withLock { slots -> Lookup in
            switch slots[key] {
            case .loading(let task)?: return .loading(task)
            case .loaded(let weak)?:
                if let runner = weak.runner { return .ready(runner) }
            case nil: break
            }
            let task = Task { try await load() }
            slots[key] = .loading(task)
            return .loading(task)
        }
        switch slot {
        case .ready(let runner):
            return runner
        case .loading(let task):
            do {
                let runner = try await task.value
                slots.withLock { slots in
                    if case .loading(let current)? = slots[key], current == task { slots[key] = .loaded(WeakRunner(runner: runner)) }
                }
                return runner
            } catch {
                slots.withLock { slots in
                    if case .loading(let current)? = slots[key], current == task { slots[key] = nil }
                }
                throw error
            }
        }
    }
}
