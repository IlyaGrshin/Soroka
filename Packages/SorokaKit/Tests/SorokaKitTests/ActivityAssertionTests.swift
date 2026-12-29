import Foundation
import Synchronization
import Testing
import SorokaCore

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
            let activity = ActivityAssertion(options: ActivityAssertion.dictation, reason: "test", backend: backend)
            activity.hold()
        }
        #expect(backend.counts.withLock { ($0.begun, $0.ended) } == (1, 1))
    }

    @Test func dictationAllowsIdleSleep() {
        #expect(ActivityAssertion.dictation.contains(.latencyCritical))
        #expect(!ActivityAssertion.dictation.contains(.idleSystemSleepDisabled))
    }
}
