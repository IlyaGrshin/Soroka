import CoreGraphics
import IOKit.hid
import Foundation
import os
import Synchronization
import SorokaCore

/// Push-to-talk events from the dictation key (Fn/🌐 or a right-hand modifier, `DictationKey`).
public enum HotkeyEvent: Sendable {
    /// The key went down. `eventTime` is when the HID event happened, `callbackTime` when we saw it.
    case pressed(eventTime: Timestamp, callbackTime: Timestamp)
    case released(eventTime: Timestamp, callbackTime: Timestamp)
    /// Another key was pressed while the dictation key was held (Fn+F1, ⌥+letter…): not a dictation gesture.
    case cancelled
    /// Esc with the dictation key up (cancels a hands-free dictation, `TapToLock`). Esc still reaches the app.
    case escape
}

/// The push-to-talk key.
///
/// `fn` needs Input Monitoring: a listen-only event tap plus IOHIDManager (on macOS 27 the built-in keyboard's 🌐 key
/// set to "Do Nothing" produces no CGEvent at all, only HID values). The right-hand modifiers are read by an
/// *active* (filtering) session event tap, which macOS gates by Accessibility trust instead of Input Monitoring
/// (verified on macOS 27: without Accessibility `tapCreate(.defaultTap)` returns nil, a listen-only tap is created
/// but delivers no keys without Input Monitoring). The tap passes every event through unchanged and only looks at
/// the key code of modifier changes, *whether* a key went down (chord cancel) and, with the dictation key up, whether
/// it was Esc (hands-free cancel); no other key is ever read.
public enum DictationKey: String, CaseIterable, Sendable {
    case fn
    case rightOption
    case rightCommand

    /// Virtual key code of the key's `flagsChanged` events.
    public var keyCode: Int64 {
        switch self {
        case .fn: 63
        case .rightOption: 61
        case .rightCommand: 54
        }
    }

    /// Needs the Input Monitoring permission (otherwise Accessibility is enough).
    public var needsInputMonitoring: Bool { self == .fn }

    /// Device-dependent flag bit of the right-hand modifier (`NX_DEVICERALTKEYMASK`, `NX_DEVICERCMDKEYMASK`).
    var deviceMask: UInt64 {
        switch self {
        case .fn: 0
        case .rightOption: 0x40
        case .rightCommand: 0x10
        }
    }

    /// Whether the key is down after a `flagsChanged` event with `keyCode` and `flags`; nil if the event is about
    /// another key.
    public func isDown(keyCode: Int64, flags: CGEventFlags) -> Bool? {
        guard keyCode == self.keyCode else { return nil }
        switch self {
        case .fn: return flags.contains(.maskSecondaryFn)
        case .rightOption, .rightCommand: return flags.rawValue & deviceMask != 0
        }
    }
}

/// Event tap on its own high-priority thread with a run loop, so hotkey latency does not depend on main-thread load.
/// Fn: listen-only tap + HID (Input Monitoring). Right-hand modifiers: pass-through active tap (Accessibility only).
public final class FnKeyMonitor: @unchecked Sendable {
    public static let fnKeyCode: Int64 = 63
    static let escapeKeyCode: Int64 = 53

    private let continuation: AsyncStream<HotkeyEvent>.Continuation
    public let events: AsyncStream<HotkeyEvent>
    private let state = Mutex(State())
    // periphery:ignore - keeps a handle on the event thread for its lifetime
    private var thread: Thread?
    private var tap: CFMachPort?
    private var runLoop: CFRunLoop?
    /// The key listened to (`start(key:)`).
    public private(set) var key: DictationKey = .fn

    private struct State {
        var key: DictationKey = .fn
        var fnDown = false
        var chord = false
    }

    public init() {
        (events, continuation) = AsyncStream<HotkeyEvent>.makeStream(bufferingPolicy: .bufferingNewest(16))
    }

    /// Input Monitoring (needed for Fn only).
    public static var hasPermission: Bool { CGPreflightListenEventAccess() }

    @discardableResult
    public static func requestPermission() -> Bool { CGRequestListenEventAccess() }

    public var isRunning: Bool { tap != nil }

    /// Listens to `key`; a monitor running for another key is restarted (the event stream stays the same).
    public func start(key: DictationKey) throws {
        if tap != nil, key == self.key { return }
        if tap != nil { stop() }
        self.key = key
        state.withLock { $0 = State(key: key) }
        try start()
    }

    public func start() throws {
        guard tap == nil else { return }
        let key = key
        let mask = CGEventMask(1 << CGEventType.flagsChanged.rawValue) | CGEventMask(1 << CGEventType.keyDown.rawValue)
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        // Listen-only taps are gated by Input Monitoring, active (filtering) taps by Accessibility. The active tap
        // returns every event unchanged.
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap,
                                          options: key.needsInputMonitoring ? .listenOnly : .defaultTap,
                                          eventsOfInterest: mask, callback: fnTapCallback, userInfo: refcon) else {
            throw SorokaError.permissionDenied(key.needsInputMonitoring ? "Input Monitoring" : "Accessibility")
        }
        self.tap = tap
        let ready = DispatchSemaphore(value: 0)
        let thread = Thread { [weak self] in
            guard let self, let tap = self.tap else { return }
            let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
            self.runLoop = CFRunLoopGetCurrent()
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            if key == .fn { self.startHID(on: CFRunLoopGetCurrent()) }
            ready.signal()
            CFRunLoopRun()
        }
        thread.name = "com.grshn.soroka.hotkey"
        thread.qualityOfService = .userInteractive
        thread.start()
        self.thread = thread
        ready.wait()
    }

    public func stop() {
        if let tap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        if let hidManager { IOHIDManagerClose(hidManager, IOOptionBits(kIOHIDOptionsTypeNone)) }
        hidManager = nil
        if let runLoop { CFRunLoopStop(runLoop) }
        tap = nil
        runLoop = nil
        thread = nil
        // A key held while switching must not leave a dictation running.
        let wasDown = state.withLock { s -> Bool in
            defer { s.fnDown = false; s.chord = false }
            return s.fnDown && !s.chord
        }
        if wasDown { continuation.yield(.cancelled) }
    }

    fileprivate func handle(type: CGEventType, event: CGEvent) {
        let callbackTime = Timestamp.now()
        switch type {
        case .tapDisabledByTimeout, .tapDisabledByUserInput:
            hotkeyLog.error("event tap disabled (\(type.rawValue)), re-enabling")
            if let tap { CGEvent.tapEnable(tap: tap, enable: true) }
        case .keyDown:
            // Held: only *that* a key went down matters (chord cancel). Up: only whether it is Esc.
            let held = state.withLock { s -> Bool? in
                guard s.fnDown else { return false }
                guard !s.chord else { return nil }
                s.chord = true
                return true
            }
            if held == true {
                continuation.yield(.cancelled)
            } else if held == false, event.getIntegerValueField(.keyboardEventKeycode) == Self.escapeKeyCode {
                continuation.yield(.escape)
            }
        case .flagsChanged:
            let key = state.withLock { $0.key }
            guard let down = key.isDown(keyCode: event.getIntegerValueField(.keyboardEventKeycode), flags: event.flags)
            else { return }
            keyChanged(down: down, eventTime: Timestamp.fromEventTimestamp(event.timestamp, fallback: callbackTime),
                       callbackTime: callbackTime)
        default:
            break
        }
    }

    /// Key state from either source (event tap or HID); duplicates are ignored, so both can be active.
    fileprivate func keyChanged(down: Bool, eventTime: Timestamp, callbackTime: Timestamp) {
        let emit = state.withLock { s -> HotkeyEvent? in
            guard down != s.fnDown else { return nil }
            s.fnDown = down
            if down {
                s.chord = false
                return .pressed(eventTime: eventTime, callbackTime: callbackTime)
            }
            return s.chord ? nil : .released(eventTime: eventTime, callbackTime: callbackTime)
        }
        if let emit { continuation.yield(emit) }
    }

    // MARK: HID fallback

    /// On macOS 27 the built-in keyboard's 🌐 key produces no CGEvent at all when set to "Do Nothing", so Fn is also
    /// read from the keyboard itself: Apple vendor top-case page 0xFF, usage 0x03 (what Karabiner calls `keyboard_fn`).
    /// Covered by the same Input Monitoring permission; non-seizing, other apps still get the key. Runs on every
    /// macOS version (15 included; the event tap and HID values are deduplicated, so either source is enough).
    private var hidManager: IOHIDManager?

    fileprivate func startHID(on runLoop: CFRunLoop) {
        let manager = IOHIDManagerCreate(kCFAllocatorDefault, IOOptionBits(kIOHIDOptionsTypeNone))
        IOHIDManagerSetDeviceMatchingMultiple(manager, [
            [kIOHIDDeviceUsagePageKey: kHIDPage_GenericDesktop, kIOHIDDeviceUsageKey: kHIDUsage_GD_Keyboard],
            [kIOHIDDeviceUsagePageKey: 0xFF, kIOHIDDeviceUsageKey: 0x01], // Apple top case (built-in keyboards)
        ] as CFArray)
        IOHIDManagerSetInputValueMatching(manager, [kIOHIDElementUsagePageKey: 0xFF, kIOHIDElementUsageKey: 0x03] as CFDictionary)
        IOHIDManagerRegisterInputValueCallback(manager, fnHIDCallback, Unmanaged.passUnretained(self).toOpaque())
        IOHIDManagerScheduleWithRunLoop(manager, runLoop, CFRunLoopMode.defaultMode.rawValue)
        let result = IOHIDManagerOpen(manager, IOOptionBits(kIOHIDOptionsTypeNone))
        if result != kIOReturnSuccess { hotkeyLog.error("IOHIDManagerOpen failed: \(result)") }
        hidManager = manager
    }

    fileprivate func handleHID(_ value: IOHIDValue) {
        let element = IOHIDValueGetElement(value)
        guard IOHIDElementGetUsagePage(element) == 0xFF, IOHIDElementGetUsage(element) == 0x03 else { return }
        let callbackTime = Timestamp.now()
        // HID timestamps are mach absolute time; fall back to the callback time if they look off.
        let candidate = Timestamp.fromAbsolute(IOHIDValueGetTimeStamp(value))
        let eventTime = (0...1_000).contains(candidate.milliseconds(to: callbackTime)) ? candidate : callbackTime
        keyChanged(down: IOHIDValueGetIntegerValue(value) != 0, eventTime: eventTime, callbackTime: callbackTime)
    }
}

// periphery:ignore:parameters result,sender - IOHIDValueCallback signature
private func fnHIDCallback(context: UnsafeMutableRawPointer?, result: IOReturn, sender: UnsafeMutableRawPointer?,
                           value: IOHIDValue) {
    guard let context else { return }
    Unmanaged<FnKeyMonitor>.fromOpaque(context).takeUnretainedValue().handleHID(value)
}

private let hotkeyLog = Logger(subsystem: "com.grshn.soroka", category: "hotkey")

// periphery:ignore:parameters proxy - CGEventTapCallBack signature
private func fnTapCallback(proxy: CGEventTapProxy, type: CGEventType, event: CGEvent,
                           refcon: UnsafeMutableRawPointer?) -> Unmanaged<CGEvent>? {
    if let refcon {
        Unmanaged<FnKeyMonitor>.fromOpaque(refcon).takeUnretainedValue().handle(type: type, event: event)
    }
    return Unmanaged.passUnretained(event)
}

extension Timestamp {
    /// `CGEvent.timestamp` is nanoseconds of mach absolute time. Falls back to `fallback` if the value
    /// looks inconsistent (clock domain mismatch), so latency metrics never go negative.
    static func fromEventTimestamp(_ nanoseconds: CGEventTimestamp, fallback: Timestamp) -> Timestamp {
        let ticks = UInt64(Double(nanoseconds) / nanosPerTick)
        let candidate = Self.fromAbsolute(ticks)
        let delta = candidate.milliseconds(to: fallback)
        return (0...1_000).contains(delta) ? candidate : fallback
    }
}
