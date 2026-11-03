import SorokaCore

/// What each dictation key event (and each of the gesture's timers) means now: start, lock hands-free, end, cancel,
/// or show why dictation can't start yet (pure, unit-tested; `AppModel` carries out the commands, one input at a time).
/// Holds the double-press gesture (`TapToLock`) and whether a "not ready yet" notice is up.
public struct DictationKeyFlow: Sendable {
    /// What the app is doing when an input arrives.
    public struct Context: Sendable {
        /// The recognizer is loaded (a press can start a dictation).
        public var engineReady: Bool
        /// Idle and able to dictate.
        public var ready: Bool
        /// A dictation is recording.
        public var listening: Bool

        public init(engineReady: Bool, ready: Bool, listening: Bool) {
            self.engineReady = engineReady
            self.ready = ready
            self.listening = listening
        }
    }

    public enum Input: Sendable {
        /// A key event, handled at `now`.
        case key(HotkeyEvent, now: Timestamp)
        /// A tap's wait for the second press ran out.
        case gapEnded(now: Timestamp)
        /// A hands-free dictation reached `TapToLock.maxLocked`.
        case lockLimit(now: Timestamp)
    }

    public enum Timer: Sendable, Equatable {
        case gapEnded
        case lockLimit
    }

    public enum Command: Sendable, Equatable {
        /// Dictation can't work yet: say why at the caret until the key is released.
        case showNotice(String)
        /// The key that showed the notice was let go: take it away (no dictation starts, even if the engine is up now).
        case dismissNotice
        /// Start a dictation (`pressed`: when the key went down; `callback`: when the monitor saw it).
        case start(pressed: Timestamp, callback: Timestamp)
        /// The dictation goes on hands-free.
        case lock
        /// Stop recording and insert the rest.
        case end(at: Timestamp)
        /// Stop recording, insert nothing more.
        case cancel
        /// Deliver `timer` as an input after `seconds` (replacing a pending one).
        case schedule(Timer, after: Double)
        case stopTimer
    }

    private var gesture = TapToLock()
    /// A press before dictation works put a notice up; its release takes it away.
    private var noticeShown = false

    public init() {}

    /// `notice`: why dictation can't work yet (nil: nothing to say), asked only for a press before the engine is up.
    public mutating func handle(_ input: Input, _ context: Context, notice: () -> String?) -> [Command] {
        switch input {
        case let .key(event, now):
            return key(event, now: now, context, notice: notice)
        case .gapEnded(let now):
            return gesture.timedOut(at: now) == .end ? end(at: now, context) : []
        case .lockLimit(let now):
            guard gesture.isLocked else { return [] }
            gesture.reset()
            return end(at: now, context)
        }
    }

    private mutating func key(_ event: HotkeyEvent, now: Timestamp, _ context: Context, notice: () -> String?) -> [Command] {
        let pressed = if case .pressed = event { true } else { false }
        if noticeShown, !pressed {
            noticeShown = false
            return [.dismissNotice]
        }
        guard context.engineReady else {
            guard pressed, let text = notice() else { return [] }
            noticeShown = true
            return [.showNotice(text)]
        }
        switch event {
        case let .pressed(eventTime, callbackTime):
            switch gesture.pressed(at: eventTime) {
            case .start:
                guard context.ready else {
                    gesture.reset()
                    return []
                }
                return [.start(pressed: eventTime, callback: callbackTime)]
            case .lock:
                guard context.listening else {
                    gesture.reset()
                    return []
                }
                return [.lock, .schedule(.lockLimit, after: TapToLock.maxLocked)]
            case .end:
                return end(at: eventTime, context)
            default:
                return []
            }
        case let .released(eventTime, _):
            switch gesture.released(at: eventTime) {
            case .wait(let until):
                return [.schedule(.gapEnded, after: max(0, now.milliseconds(to: until)) / 1_000)]
            case .end:
                return end(at: eventTime, context)
            default:
                return []
            }
        case .cancelled:
            return cancel(context)
        case .escape:
            return gesture.escape() == .cancel ? cancel(context) : []
        }
    }

    private func end(at time: Timestamp, _ context: Context) -> [Command] {
        context.listening ? [.stopTimer, .end(at: time)] : []
    }

    private mutating func cancel(_ context: Context) -> [Command] {
        gesture.reset()
        return context.listening ? [.stopTimer, .cancel] : [.stopTimer]
    }
}
