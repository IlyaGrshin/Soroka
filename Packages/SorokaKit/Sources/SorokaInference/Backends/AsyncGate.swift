import Foundation

/// FIFO async mutex. Concurrent `run` calls into one Core AI model on the Neural Engine can hang inside the runtime
/// (seen with Parakeet: 15 overlapping encoder calls from `CallTranscriber` segments + language ID, 0 % CPU, never
/// returning), so each engine passes its encoder calls through a gate: one at a time, in arrival order.
public actor AsyncGate {
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    public init() {}

    public func acquire() async {
        guard busy else { busy = true; return }
        await withCheckedContinuation { waiters.append($0) }
    }

    public func release() {
        if waiters.isEmpty { busy = false } else { waiters.removeFirst().resume() }
    }
}

extension AsyncGate {
    /// Runs `body` while holding the gate.
    public nonisolated func run<T>(_ body: () async throws -> sending T) async throws -> sending T {
        await acquire()
        do {
            let result = try await body()
            await release()
            return result
        } catch {
            await release()
            throw error
        }
    }
}
