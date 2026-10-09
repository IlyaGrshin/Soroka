import Foundation
import Synchronization

/// Async mutex for model calls. Concurrent `run` calls into one model on the Neural Engine can hang inside the
/// runtime (seen with Parakeet: 15 overlapping encoder calls from `CallTranscriber` segments + language ID, 0 % CPU,
/// never returning; seen on Core AI, kept for Core ML), so `CoreMLRunner.run` passes through a gate: one call at a time.
///
/// Waiters are served in arrival order, except that urgent ones (task priority ≥ `.userInitiated`: dictation segments
/// and the speculative tail) go ahead of the rest (live partial passes, call segments). A waiter whose task is
/// cancelled leaves the queue at once and throws `CancellationError`, so an obsolete pass never occupies the model.
public final class AsyncGate: Sendable {
    private struct Waiter {
        var id: UInt64
        var urgent: Bool
        var continuation: CheckedContinuation<Void, any Error>
    }

    private struct State {
        var busy = false
        var waiters: [Waiter] = []
        var nextID: UInt64 = 0
    }

    private let state = Mutex(State())

    public init() {}

    /// Waits for the gate. Throws `CancellationError` (without taking the gate) if the task is or gets cancelled first.
    public func acquire() async throws {
        let urgent = Task.currentPriority >= .userInitiated
        let id = state.withLock { s in
            s.nextID &+= 1
            return s.nextID
        }
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                // Checked under the lock: a cancellation handler that already ran found no waiter to remove.
                let granted: Bool? = state.withLock { s in
                    if Task.isCancelled { return false }
                    if !s.busy {
                        s.busy = true
                        return true
                    }
                    s.waiters.append(Waiter(id: id, urgent: urgent, continuation: continuation))
                    return nil
                }
                switch granted {
                case true?: continuation.resume()
                case false?: continuation.resume(throwing: CancellationError())
                case nil: break
                }
            }
        } onCancel: {
            let removed = state.withLock { s -> CheckedContinuation<Void, any Error>? in
                guard let index = s.waiters.firstIndex(where: { $0.id == id }) else { return nil }
                return s.waiters.remove(at: index).continuation
            }
            removed?.resume(throwing: CancellationError())
        }
    }

    /// Hands the gate to the next waiter (urgent first), or frees it.
    public func release() {
        let next = state.withLock { s -> CheckedContinuation<Void, any Error>? in
            guard !s.waiters.isEmpty else {
                s.busy = false
                return nil
            }
            let index = s.waiters.firstIndex(where: \.urgent) ?? 0
            return s.waiters.remove(at: index).continuation
        }
        next?.resume()
    }

    /// Number of tasks waiting (tests, diagnostics).
    public var waiting: Int { state.withLock { $0.waiters.count } }
}

extension AsyncGate {
    /// Runs `body` while holding the gate.
    public func run<T>(_ body: () async throws -> sending T) async throws -> sending T {
        try await acquire()
        defer { release() }
        return try await body()
    }
}
