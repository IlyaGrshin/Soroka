import Synchronization
import Testing
import SorokaInference

@Suite struct AsyncGateTests {
    /// Polls until `condition` holds (state changes come from other tasks); fails after ~2 s.
    static func eventually(_ condition: () -> Bool) async throws {
        for _ in 0..<2_000 where !condition() { try await Task.sleep(for: .milliseconds(1)) }
        #expect(condition())
    }

    @Test func cancelledWaiterLeavesTheQueue() async throws {
        let gate = AsyncGate()
        try await gate.acquire()
        let stale = Task { try await gate.acquire() }
        try await Self.eventually { gate.waiting == 1 }
        stale.cancel()
        // The waiter is dropped while the gate is still held: it does not wait for a release.
        await #expect(throws: CancellationError.self) { try await stale.value }
        #expect(gate.waiting == 0)
        // The holder is unaffected; the next acquirer gets the gate after the release.
        let next = Task { try await gate.acquire() }
        try await Self.eventually { gate.waiting == 1 }
        gate.release()
        try await next.value
        gate.release()
    }

    @Test func cancelledTaskDoesNotTakeAFreeGate() async throws {
        let gate = AsyncGate()
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await gate.acquire()
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        // Still free: an acquire succeeds at once.
        try await gate.acquire()
        gate.release()
    }

    @Test func urgentWaitersGoFirst() async throws {
        let gate = AsyncGate()
        try await gate.acquire()
        let order = Mutex<[String]>([])
        let background = Task(priority: .utility) {
            try await gate.run { order.withLock { $0.append("utility") } }
        }
        try await Self.eventually { gate.waiting == 1 }
        let urgent = Task(priority: .userInitiated) {
            try await gate.run { order.withLock { $0.append("userInitiated") } }
        }
        try await Self.eventually { gate.waiting == 2 }
        gate.release()
        try await urgent.value
        try await background.value
        #expect(order.withLock { $0 } == ["userInitiated", "utility"])
    }

    /// The Dev journal's word-alignment pass (utility priority, after the insertion) yields to the next dictation's
    /// segments but still finishes once they are done: a burst of urgent passes does not leave it waiting forever.
    @Test func backgroundPassCompletesAfterAnUrgentBurst() async throws {
        let gate = AsyncGate()
        try await gate.acquire()
        let order = Mutex<[String]>([])
        let alignment = Task(priority: .utility) {
            try await gate.run { order.withLock { $0.append("alignment") } }
        }
        try await Self.eventually { gate.waiting == 1 }
        var urgent: [Task<Void, any Error>] = []
        for index in 0..<3 {
            urgent.append(Task(priority: .userInitiated) {
                try await gate.run { order.withLock { $0.append("segment\(index)") } }
            })
            try await Self.eventually { gate.waiting == index + 2 }
        }
        gate.release()
        for task in urgent { try await task.value }
        try await alignment.value
        #expect(order.withLock { $0.last } == "alignment")
        #expect(order.withLock { $0.count } == 4)
        #expect(gate.waiting == 0)
        // The gate is free again.
        try await gate.acquire()
        gate.release()
    }

    @Test func runReleasesOnError() async throws {
        struct Failure: Error {}
        let gate = AsyncGate()
        await #expect(throws: Failure.self) { try await gate.run { throw Failure() } }
        try await gate.acquire()
        gate.release()
    }
}
