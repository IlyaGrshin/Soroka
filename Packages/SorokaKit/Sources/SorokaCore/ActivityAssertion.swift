import Foundation
import Synchronization

/// Begins and ends `ProcessInfo` activities; a seam so tests can count them.
public protocol ActivityBackend: Sendable {
    func begin(options: ProcessInfo.ActivityOptions, reason: String) -> any NSObjectProtocol
    func end(_ activity: any NSObjectProtocol)
}

public struct ProcessInfoActivityBackend: ActivityBackend {
    public init() {}
    public func begin(options: ProcessInfo.ActivityOptions, reason: String) -> any NSObjectProtocol {
        ProcessInfo.processInfo.beginActivity(options: options, reason: reason)
    }
    public func end(_ activity: any NSObjectProtocol) { ProcessInfo.processInfo.endActivity(activity) }
}

/// A `ProcessInfo` activity held only while latency-critical work runs (a dictation, a call), so a windowless
/// menu-bar app is not App Napped then (timer coalescing, lowered priority) and holds nothing while idle.
/// `hold()` / `release()` are idempotent (begin and end stay balanced however often they are called); deinit releases.
public final class ActivityAssertion: Sendable {
    /// Dictation: no App Nap, precise timers. Idle system sleep stays allowed (`.userInitiated` alone would block it).
    public static let dictation: ProcessInfo.ActivityOptions = [.userInitiatedAllowingIdleSystemSleep, .latencyCritical]
    /// Calls and captions: no App Nap and no idle system sleep while recording or processing the call.
    public static let call: ProcessInfo.ActivityOptions = [.userInitiated]

    private let options: ProcessInfo.ActivityOptions
    private let reason: String
    private let backend: any ActivityBackend
    private let token = Mutex<(any NSObjectProtocol)?>(nil)

    public init(options: ProcessInfo.ActivityOptions, reason: String, backend: any ActivityBackend = ProcessInfoActivityBackend()) {
        self.options = options
        self.reason = reason
        self.backend = backend
    }

    public var isHeld: Bool { token.withLock { $0 != nil } }

    public func hold() {
        token.withLock { token in
            guard token == nil else { return }
            token = backend.begin(options: options, reason: reason)
        }
    }

    public func release() {
        guard let activity = token.withLock({ token in defer { token = nil }; return token }) else { return }
        backend.end(activity)
    }

    /// `hold()` when `active`, otherwise `release()`.
    public func set(_ active: Bool) { active ? hold() : release() }

    deinit { release() }
}
