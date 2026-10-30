import SorokaCore

/// Hands-free dictation by a double press of the dictation key (pure, unit-tested; `AppModel` carries out its
/// actions). Holding the key works as before. A short press (a tap, under `tapMax`) does not end the dictation at
/// its release: the recording goes on for `gap`, and a second press within it locks it, so the key can be let go.
/// One more press ends a locked dictation; Esc cancels it. With no second press the dictation ends when `gap` runs
/// out (`timedOut`).
public struct TapToLock: Sendable, Equatable {
    public enum Action: Sendable, Equatable {
        /// Start a dictation (the key went down with nothing running).
        case start
        /// The dictation goes on hands-free.
        case lock
        /// End the dictation and insert the rest (a release after holding, a press while locked, the gap ran out).
        case end
        /// A tap: keep recording and call `timedOut` at `until`.
        case wait(until: Timestamp)
        /// Stop without inserting more (Esc while locked or waiting).
        case cancel
        case ignore
    }

    /// A press shorter than this is a tap (s).
    public static let tapMax = 0.3
    /// The second press of a double press comes within this after the first release (s).
    public static let gap = 0.4
    /// A locked dictation ends by itself after this long (s).
    public static let maxLocked: Double = 20 * 60

    enum State: Sendable, Equatable {
        case idle
        case holding(since: Timestamp)
        case waiting(until: Timestamp)
        case locked
        /// Ending a locked dictation: the key that ended it is still down.
        case stopping
    }

    private(set) var state = State.idle

    public init() {}

    public var isLocked: Bool { state == .locked }

    public mutating func pressed(at time: Timestamp) -> Action {
        switch state {
        case .idle:
            state = .holding(since: time)
            return .start
        case .waiting(let until):
            guard time <= until else {
                state = .idle // the gap ran out before its timer came: that dictation ends, this press is dropped
                return .end
            }
            state = .locked
            return .lock
        case .locked:
            state = .stopping
            return .end
        case .holding, .stopping:
            return .ignore
        }
    }

    public mutating func released(at time: Timestamp) -> Action {
        switch state {
        case .holding(let since):
            if since.milliseconds(to: time) < Self.tapMax * 1_000 {
                let until = Timestamp(ticks: time.ticks + UInt64(Self.gap * 1e9 / Timestamp.nanosPerTick))
                state = .waiting(until: until)
                return .wait(until: until)
            }
            state = .idle
            return .end
        case .stopping:
            state = .idle
            return .ignore
        case .idle, .waiting, .locked:
            return .ignore // a locked dictation keeps going when the second press is let go
        }
    }

    /// The `wait` deadline came.
    public mutating func timedOut(at time: Timestamp) -> Action {
        guard case .waiting(let until) = state, until <= time else { return .ignore }
        state = .idle
        return .end
    }

    /// Esc: cancels a locked or waiting dictation (while the key is held, any key is already a chord).
    public mutating func escape() -> Action {
        switch state {
        case .locked, .waiting:
            state = .idle
            return .cancel
        default:
            return .ignore
        }
    }

    /// The dictation ended another way (a chord, an error, the time limit).
    public mutating func reset() { state = .idle }
}
