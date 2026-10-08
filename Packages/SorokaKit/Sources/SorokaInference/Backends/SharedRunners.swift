import CoreAI
import Foundation
import Synchronization

@available(macOS 27, *)
extension CoreAIRunner {
    private static let registry = SharedRunnerRegistry<CoreAIRunner>()

    /// `ModelRuntime.forgetSharedRunners()`.
    static func forgetShared() { registry.removeAll() }

    /// A runner for these load parameters, shared by every engine that asks while one holds it: engines of the same
    /// model (dictation and calls both use GigaAM e2e_rnnt) keep one copy in memory and one `run` queue on the ANE.
    /// Concurrent requests share one load; a failed load is retried by the next request. The registry holds runners
    /// weakly — the last engine to drop a runner unloads it.
    public static func shared(url: URL, functionName: String = "main", computeUnit: ComputeUnitKind? = nil,
                              expectFrequentReshapes: Bool = false, only: Set<String>? = nil,
                              cpuBridgeAfter: Duration? = nil) async throws -> CoreAIRunner {
        let key = SharedRunnerKey(path: url.standardizedFileURL.path, functionName: functionName,
                                  computeUnit: computeUnit.map { String(describing: $0) } ?? "default",
                                  reshapes: expectFrequentReshapes, only: only?.sorted() ?? [],
                                  cpuBridgeAfter: cpuBridgeAfter.map { String(describing: $0) } ?? "")
        return try await registry.runner(for: key) {
            try await CoreAIRunner(url: url, functionName: functionName, computeUnit: computeUnit,
                                   expectFrequentReshapes: expectFrequentReshapes, only: only, cpuBridgeAfter: cpuBridgeAfter)
        }
    }
}

extension CoreMLRunner {
    private static let registry = SharedRunnerRegistry<CoreMLRunner>()

    /// `ModelRuntime.forgetSharedRunners()`.
    static func forgetShared() { registry.removeAll() }

    /// A runner for these load parameters, shared like `CoreAIRunner.shared` (one copy and one `run` queue per asset).
    public static func shared(url: URL, functionName: String = "main", computeUnit: ComputeUnit? = nil,
                              only: Set<String>? = nil, cpuBridgeAfter: Duration? = nil) async throws -> CoreMLRunner {
        let key = SharedRunnerKey(path: url.standardizedFileURL.path, functionName: functionName,
                                  computeUnit: computeUnit.map { String(describing: $0) } ?? "default",
                                  reshapes: false, only: only?.sorted() ?? [],
                                  cpuBridgeAfter: cpuBridgeAfter.map { String(describing: $0) } ?? "")
        return try await registry.runner(for: key) {
            try await CoreMLRunner(url: url, functionName: functionName, computeUnit: computeUnit, only: only,
                                   cpuBridgeAfter: cpuBridgeAfter)
        }
    }
}

struct SharedRunnerKey: Hashable {
    // periphery:ignore - read through Hashable
    let path: String
    // periphery:ignore - read through Hashable
    let functionName: String
    // periphery:ignore - read through Hashable
    let computeUnit: String
    // periphery:ignore - read through Hashable
    let reshapes: Bool
    // periphery:ignore - read through Hashable
    let only: [String]
    // periphery:ignore - read through Hashable
    let cpuBridgeAfter: String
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
