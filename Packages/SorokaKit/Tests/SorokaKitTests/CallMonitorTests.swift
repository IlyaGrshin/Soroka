import CoreAudio
import Foundation
import Synchronization
import Testing
@testable import SorokaAudio
@testable import SorokaCore

/// Event-driven call detection (`CallMonitor`) over a fake Core Audio process list.
@Suite struct CallMonitorTests {
    final class FakeSource: AudioProcessSource, @unchecked Sendable {
        struct Process { var bundleID: String?; var pid: pid_t; var input: Bool }
        final class Token: AudioListenerToken, @unchecked Sendable {
            let cancelled = Atomic<Bool>(false)
            let onCancel: @Sendable () -> Void
            init(onCancel: @escaping @Sendable () -> Void) { self.onCancel = onCancel }
            func cancel() { if !cancelled.exchange(true, ordering: .relaxed) { onCancel() } }
        }
        struct State {
            var processes: [AudioObjectID: Process] = [:]
            var listeners: [AudioProcessProperty: (DispatchQueue, @Sendable () -> Void)] = [:]
            var added = 0
            var removed = 0
            var bundleReads = 0
        }
        let state = Mutex(State())

        func set(_ object: AudioObjectID, _ process: Process?) { state.withLock { $0.processes[object] = process } }
        var active: Set<AudioProcessProperty> { state.withLock { Set($0.listeners.keys) } }
        var balance: (added: Int, removed: Int) { state.withLock { ($0.added, $0.removed) } }

        /// Core Audio reporting a property change (delivered on the listener's queue).
        func fire(_ property: AudioProcessProperty) {
            guard let (queue, handler) = state.withLock({ $0.listeners[property] }) else { return }
            queue.async(execute: handler)
        }

        func processObjects() -> [AudioObjectID] { state.withLock { $0.processes.keys.sorted() } }
        func bundleID(_ object: AudioObjectID) -> String? {
            state.withLock { $0.bundleReads += 1; return $0.processes[object]?.bundleID }
        }
        func pid(_ object: AudioObjectID) -> pid_t { state.withLock { $0.processes[object]?.pid ?? 0 } }
        func isRunningInput(_ object: AudioObjectID) -> Bool { state.withLock { $0.processes[object]?.input ?? false } }
        func listen(_ property: AudioProcessProperty, queue: DispatchQueue,
                    _ handler: @escaping @Sendable () -> Void) -> (any AudioListenerToken)? {
            state.withLock {
                #expect($0.listeners[property] == nil, "one listener per property")
                $0.listeners[property] = (queue, handler)
                $0.added += 1
            }
            return Token { [weak self] in
                self?.state.withLock { $0.listeners[property] = nil; $0.removed += 1 }
            }
        }
    }

    final class Reports: Sendable {
        let calls = Mutex<[CallDetector.ActiveCall?]>([])
        var all: [CallDetector.ActiveCall?] { calls.withLock { $0 } }
        func add(_ call: CallDetector.ActiveCall?) { calls.withLock { $0.append(call) } }
    }

    static let zoom = CallDetector.ActiveCall(bundleID: "us.zoom.xos", pid: 501)
    static let chromeHelper = CallDetector.ActiveCall(bundleID: "com.google.Chrome.helper", pid: 777)

    /// Polls `condition` (the monitor reports asynchronously, after its debounce).
    func eventually(_ condition: () -> Bool) async throws {
        for _ in 0..<200 where !condition() { try await Task.sleep(for: .milliseconds(10)) }
    }

    @Test func callAppRuleMatchesTheOldScan() {
        let processes = [
            AudioProcessSnapshot(object: 1, bundleID: "com.apple.Music", pid: 10, isRunningInput: true),
            AudioProcessSnapshot(object: 2, bundleID: "us.zoom.xos", pid: 501, isRunningInput: false),
            AudioProcessSnapshot(object: 3, bundleID: nil, pid: 11, isRunningInput: true),
            AudioProcessSnapshot(object: 4, bundleID: "com.google.Chrome.helper", pid: 777, isRunningInput: true),
        ]
        #expect(CallDetector.firstCall(in: processes) == Self.chromeHelper)
        #expect(CallDetector.firstCall(in: Array(processes.prefix(3))) == nil)
        #expect(CallDetector.isCallApp("com.microsoft.teams2.notificationcenter"))
        #expect(!CallDetector.isCallApp(nil))
    }

    @Test func reportsCallStartAndEndFromEvents() async throws {
        let source = FakeSource()
        source.set(10, .init(bundleID: "com.apple.Music", pid: 10, input: false))
        let reports = Reports()
        let monitor = CallMonitor(source: source, debounce: .milliseconds(20))
        monitor.start { reports.add($0) }
        try await eventually { reports.all.count == 1 }
        #expect(reports.all == [nil]) // the current state on start
        // Only call app processes get a microphone listener.
        #expect(source.active == [.processList, .serviceRestarted])

        // Zoom appears (not using the mic yet): listened to, nothing reported.
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: false))
        source.fire(.processList)
        try await eventually { source.active.contains(.runningInput(20)) }
        #expect(source.active.contains(.runningInput(20)))
        #expect(reports.all == [nil])

        // Zoom takes the mic → detected.
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: true))
        source.fire(.runningInput(20))
        try await eventually { reports.all.count == 2 }
        #expect(reports.all == [nil, Self.zoom])

        // Zoom releases the mic → ended; then quits → its listener goes away.
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: false))
        source.fire(.runningInput(20))
        try await eventually { reports.all.count == 3 }
        #expect(reports.all == [nil, Self.zoom, nil])
        source.set(20, nil)
        source.fire(.processList)
        try await eventually { !source.active.contains(.runningInput(20)) }
        #expect(source.active == [.processList, .serviceRestarted])
        monitor.stop()
    }

    @Test func burstOfEventsIsOneScan() async throws {
        let source = FakeSource()
        let reports = Reports()
        let monitor = CallMonitor(source: source, debounce: .milliseconds(50))
        monitor.start { reports.add($0) }
        source.set(30, .init(bundleID: "com.google.Chrome.helper", pid: 777, input: true))
        for _ in 0..<20 { source.fire(.processList) }
        try await eventually { reports.all.count == 2 }
        monitor.stop()
        #expect(reports.all == [nil, Self.chromeHelper])
        #expect(monitor.scans == 2) // start + one for the whole burst
    }

    @Test func stopRemovesEveryListenerAndSilencesQueuedEvents() async throws {
        let source = FakeSource()
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: false))
        let reports = Reports()
        let monitor = CallMonitor(source: source, debounce: .milliseconds(20))
        monitor.start { reports.add($0) }
        #expect(source.active.count == 3)
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: true))
        source.fire(.runningInput(20)) // queued before stop
        monitor.stop()
        #expect(source.active.isEmpty)
        #expect(source.balance.added == source.balance.removed)
        try await Task.sleep(for: .milliseconds(100))
        #expect(reports.all == [nil])
    }

    @Test func deinitRemovesListeners() {
        let source = FakeSource()
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: true))
        do {
            let monitor = CallMonitor(source: source)
            monitor.start { _ in }
            #expect(source.active.count == 3)
        }
        #expect(source.active.isEmpty)
        #expect(source.balance.added == source.balance.removed)
    }

    @Test func serviceRestartRebindsProcessListeners() async throws {
        let source = FakeSource()
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: false))
        let reports = Reports()
        let monitor = CallMonitor(source: source, debounce: .milliseconds(20))
        monitor.start { reports.add($0) }
        // coreaudiod restarted: process objects are new.
        source.state.withLock { $0.processes = [40: .init(bundleID: "us.zoom.xos", pid: 501, input: true)] }
        source.fire(.serviceRestarted)
        try await eventually { reports.all.count == 2 }
        monitor.stop()
        #expect(reports.all == [nil, Self.zoom])
        #expect(source.balance.added == source.balance.removed)
    }

    @Test func bundleIDsAreReadOncePerProcess() async throws {
        let source = FakeSource()
        source.set(10, .init(bundleID: "com.apple.Music", pid: 10, input: false))
        source.set(20, .init(bundleID: "us.zoom.xos", pid: 501, input: false))
        let monitor = CallMonitor(source: source, debounce: .milliseconds(10))
        monitor.start { _ in }
        for _ in 0..<3 {
            source.fire(.processList)
            try await Task.sleep(for: .milliseconds(40))
        }
        monitor.stop()
        #expect(source.state.withLock { $0.bundleReads } == 2)
    }
}

/// `ActivityAssertion`: begin/end stay balanced, nothing is held while idle.
@Suite struct ActivityAssertionTests {
    final class Backend: ActivityBackend, @unchecked Sendable {
        let counts = Mutex((begun: 0, ended: 0, options: ProcessInfo.ActivityOptions()))
        func begin(options: ProcessInfo.ActivityOptions, reason: String) -> any NSObjectProtocol {
            counts.withLock { $0.begun += 1; $0.options = options }
            return NSObject()
        }
        func end(_ activity: any NSObjectProtocol) { counts.withLock { $0.ended += 1 } }
    }

    @Test func holdAndReleaseAreIdempotentAndBalanced() {
        let backend = Backend()
        let activity = ActivityAssertion(options: ActivityAssertion.dictation, reason: "test", backend: backend)
        #expect(!activity.isHeld)
        activity.release() // nothing to end
        activity.hold()
        activity.hold()
        #expect(activity.isHeld)
        #expect(backend.counts.withLock { $0.begun } == 1)
        activity.set(false)
        activity.release()
        #expect(backend.counts.withLock { ($0.begun, $0.ended) } == (1, 1))
        activity.set(true)
        activity.set(true)
        activity.set(false)
        #expect(backend.counts.withLock { ($0.begun, $0.ended) } == (2, 2))
    }

    @Test func deinitEndsAHeldActivity() {
        let backend = Backend()
        do {
            let activity = ActivityAssertion(options: ActivityAssertion.call, reason: "test", backend: backend)
            activity.hold()
        }
        #expect(backend.counts.withLock { ($0.begun, $0.ended) } == (1, 1))
    }

    @Test func dictationAllowsIdleSleepCallsDoNot() {
        #expect(ActivityAssertion.dictation.contains(.latencyCritical))
        #expect(!ActivityAssertion.dictation.contains(.idleSystemSleepDisabled))
        #expect(ActivityAssertion.call.contains(.idleSystemSleepDisabled))
    }
}
