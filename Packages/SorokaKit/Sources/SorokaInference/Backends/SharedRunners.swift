import CoreAI
import Foundation
import Synchronization

@available(macOS 27, *)
extension CoreAIRunner {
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
        let slot = SharedRunners.slots.withLock { slots -> SharedRunners.Lookup in
            switch slots[key] {
            case .loading(let task)?: return .loading(task)
            case .loaded(let weak)?:
                if let runner = weak.runner { return .ready(runner) }
            case nil: break
            }
            let task = Task {
                try await CoreAIRunner(url: url, functionName: functionName, computeUnit: computeUnit,
                                       expectFrequentReshapes: expectFrequentReshapes, only: only, cpuBridgeAfter: cpuBridgeAfter)
            }
            slots[key] = .loading(task)
            return .loading(task)
        }
        switch slot {
        case .ready(let runner):
            return runner
        case .loading(let task):
            do {
                let runner = try await task.value
                SharedRunners.slots.withLock { slots in
                    if case .loading(let current)? = slots[key], current == task { slots[key] = .loaded(WeakRunner(runner: runner)) }
                }
                return runner
            } catch {
                SharedRunners.slots.withLock { slots in
                    if case .loading(let current)? = slots[key], current == task { slots[key] = nil }
                }
                throw error
            }
        }
    }
}

private struct SharedRunnerKey: Hashable {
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

@available(macOS 27, *)
private struct WeakRunner {
    weak var runner: CoreAIRunner?
}

@available(macOS 27, *)
private enum SharedRunners {
    enum Slot {
        case loading(Task<CoreAIRunner, any Error>)
        case loaded(WeakRunner)
    }

    enum Lookup {
        case loading(Task<CoreAIRunner, any Error>)
        case ready(CoreAIRunner)
    }

    static let slots = Mutex<[SharedRunnerKey: Slot]>([:])
}
