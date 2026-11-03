import SorokaCore
import Testing
import SorokaInput

/// The key flow driven the way `AppModel` drives it: the app's phase follows the commands (start → listening,
/// end or cancel → ready).
private struct App {
    var flow = DictationKeyFlow()
    var engineReady = true
    var phase = Phase.ready
    var notice: String? = "Готовлю модели"
    var noticeAsked = 0

    enum Phase { case ready, listening, processing, starting }

    static func at(_ seconds: Double) -> Timestamp {
        Timestamp(ticks: 1_000_000_000 + UInt64(seconds * 1e9 / Timestamp.nanosPerTick))
    }

    mutating func send(_ input: DictationKeyFlow.Input) -> [DictationKeyFlow.Command] {
        let context = DictationKeyFlow.Context(engineReady: engineReady, ready: phase == .ready, listening: phase == .listening)
        var asked = 0
        let commands = flow.handle(input, context) {
            asked += 1
            return notice
        }
        noticeAsked += asked
        for command in commands {
            switch command {
            case .start: phase = .listening
            case .end, .cancel: phase = .ready
            default: break
            }
        }
        return commands
    }

    mutating func press(_ t: Double) -> [DictationKeyFlow.Command] {
        send(.key(.pressed(eventTime: Self.at(t), callbackTime: Self.at(t)), now: Self.at(t)))
    }

    mutating func release(_ t: Double) -> [DictationKeyFlow.Command] {
        send(.key(.released(eventTime: Self.at(t), callbackTime: Self.at(t)), now: Self.at(t)))
    }
}

@Suite struct DictationKeyFlowTests {
    @Test func holdToDictate() {
        var app = App()
        #expect(app.press(0) == [.start(pressed: App.at(0), callback: App.at(0))])
        #expect(app.release(2) == [.stopTimer, .end(at: App.at(2))])
        #expect(app.phase == .ready)
    }

    @Test func doublePressGoesHandsFreeAndOneMorePressEnds() {
        var app = App()
        _ = app.press(0)
        guard case .schedule(.gapEnded, let wait)? = app.release(0.1).first else {
            Issue.record("a tap waits for a second press")
            return
        }
        #expect(abs(wait - TapToLock.gap) < 0.01)
        #expect(app.press(0.3) == [.lock, .schedule(.lockLimit, after: TapToLock.maxLocked)])
        #expect(app.release(0.4).isEmpty) // let go: still recording
        #expect(app.phase == .listening)
        #expect(app.press(60) == [.stopTimer, .end(at: App.at(60))])
        #expect(app.release(60.1).isEmpty)
    }

    @Test func aTapEndsWhenItsWaitRunsOut() {
        var app = App()
        _ = app.press(0)
        _ = app.release(0.1)
        #expect(app.send(.gapEnded(now: App.at(0.2))).isEmpty) // too early: a stale timer
        #expect(app.send(.gapEnded(now: App.at(0.6))) == [.stopTimer, .end(at: App.at(0.6))])
    }

    @Test func escapeCancelsAHandsFreeDictation() {
        var app = App()
        _ = app.press(0)
        _ = app.release(0.1)
        _ = app.press(0.3)
        _ = app.release(0.4)
        #expect(app.send(.key(.escape, now: App.at(5))) == [.stopTimer, .cancel])
        #expect(app.phase == .ready)
        #expect(app.send(.key(.escape, now: App.at(6))).isEmpty) // nothing running
    }

    @Test func escapeWhileHoldingDoesNothing() {
        var app = App()
        _ = app.press(0)
        #expect(app.send(.key(.escape, now: App.at(1))).isEmpty)
        #expect(app.phase == .listening)
    }

    @Test func aChordCancels() {
        var app = App()
        _ = app.press(0)
        #expect(app.send(.key(.cancelled, now: App.at(0.5))) == [.stopTimer, .cancel])
        #expect(app.press(1) == [.start(pressed: App.at(1), callback: App.at(1))]) // the gesture starts over
    }

    @Test func handsFreeEndsAtTheTimeLimit() {
        var app = App()
        _ = app.press(0)
        _ = app.release(0.1)
        _ = app.press(0.3)
        #expect(app.send(.lockLimit(now: App.at(1_200))) == [.stopTimer, .end(at: App.at(1_200))])
        #expect(app.send(.lockLimit(now: App.at(1_201))).isEmpty) // not locked any more
    }

    @Test func pressWhileTheLastDictationIsStillInsertingIsDropped() {
        var app = App()
        _ = app.press(0)
        _ = app.release(2)
        app.phase = .processing // the end is still inserting
        #expect(app.press(2.5).isEmpty)
        app.phase = .ready
        #expect(app.release(2.6).isEmpty) // its release does not end anything
        #expect(app.press(3) == [.start(pressed: App.at(3), callback: App.at(3))])
    }

    @Test func pressBeforeTheEngineIsUpShowsWhyUntilTheRelease() {
        var app = App()
        app.engineReady = false
        app.phase = .starting
        #expect(app.press(0) == [.showNotice("Готовлю модели")])
        // The engine comes up while the key is held: the release only takes the notice away.
        app.engineReady = true
        app.phase = .ready
        #expect(app.release(3) == [.dismissNotice])
        #expect(app.press(4) == [.start(pressed: App.at(4), callback: App.at(4))])
    }

    @Test func nothingToSayBeforeTheEngineIsUp() {
        var app = App()
        app.engineReady = false
        app.notice = nil
        #expect(app.press(0).isEmpty)
        #expect(app.release(1).isEmpty)
        #expect(app.noticeAsked == 1) // asked only for the press
    }

    @Test func aDoublePressAfterTheDictationFailedToStartIsNotHandsFree() {
        var app = App()
        _ = app.press(0)
        app.phase = .ready // the start failed (the microphone threw)
        _ = app.release(0.1)
        #expect(app.press(0.3).isEmpty) // a second press while not listening: no hands-free
        #expect(app.press(1) == [.start(pressed: App.at(1), callback: App.at(1))])
    }
}
