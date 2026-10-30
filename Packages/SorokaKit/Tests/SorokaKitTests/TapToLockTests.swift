import SorokaCore
import Testing
@testable import SorokaInput

@Suite struct TapToLockTests {
    /// `seconds` after a fixed origin.
    static func at(_ seconds: Double) -> Timestamp {
        Timestamp(ticks: 1_000_000_000 + UInt64(seconds * 1e9 / Timestamp.nanosPerTick))
    }

    @Test func holdingWorksAsBefore() {
        var gesture = TapToLock()
        #expect(gesture.pressed(at: Self.at(0)) == .start)
        #expect(gesture.released(at: Self.at(2)) == .end)
        #expect(gesture.pressed(at: Self.at(3)) == .start) // idle again
    }

    @Test func doublePressLocksAndOnePressEnds() {
        var gesture = TapToLock()
        #expect(gesture.pressed(at: Self.at(0)) == .start)
        guard case .wait = gesture.released(at: Self.at(0.1)) else { Issue.record("a tap waits"); return }
        #expect(gesture.pressed(at: Self.at(0.3)) == .lock)
        #expect(gesture.isLocked)
        #expect(gesture.released(at: Self.at(0.4)) == .ignore) // let go: still recording
        #expect(gesture.timedOut(at: Self.at(0.6)) == .ignore)
        #expect(gesture.pressed(at: Self.at(30)) == .end)
        #expect(gesture.released(at: Self.at(30.1)) == .ignore)
        #expect(gesture.pressed(at: Self.at(31)) == .start)
    }

    @Test func aTapWithoutASecondPressEndsWhenTheGapRunsOut() {
        var gesture = TapToLock()
        _ = gesture.pressed(at: Self.at(0))
        guard case .wait(let until) = gesture.released(at: Self.at(0.1)) else { Issue.record("a tap waits"); return }
        #expect(gesture.timedOut(at: Self.at(0.2)) == .ignore) // too early
        #expect(gesture.timedOut(at: until) == .end)
        #expect(gesture.pressed(at: Self.at(1)) == .start)
    }

    @Test func aLateSecondPressDoesNotLock() {
        var gesture = TapToLock()
        _ = gesture.pressed(at: Self.at(0))
        _ = gesture.released(at: Self.at(0.1))
        #expect(gesture.pressed(at: Self.at(0.9)) == .end) // its timer has not come yet: end, drop this press
        #expect(!gesture.isLocked)
    }

    @Test func escapeCancelsALockedOrWaitingDictationOnly() {
        var gesture = TapToLock()
        #expect(gesture.escape() == .ignore)
        _ = gesture.pressed(at: Self.at(0))
        #expect(gesture.escape() == .ignore) // held: a chord, handled as a cancel by the key monitor
        _ = gesture.released(at: Self.at(0.1))
        #expect(gesture.escape() == .cancel)
        _ = gesture.pressed(at: Self.at(1))
        _ = gesture.released(at: Self.at(1.1))
        _ = gesture.pressed(at: Self.at(1.2))
        #expect(gesture.escape() == .cancel)
        #expect(gesture.pressed(at: Self.at(2)) == .start)
    }
}
