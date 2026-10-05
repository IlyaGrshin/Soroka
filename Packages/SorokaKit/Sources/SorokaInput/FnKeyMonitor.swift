import CoreGraphics
import IOKit.hid
import Foundation
import os
import Synchronization
import SorokaCore
import SorokaMetrics

/// Push-to-talk events from the Fn (🌐) key.
public enum HotkeyEvent: Sendable {
    /// Fn went down. `eventTime` is when the HID event happened, `callbackTime` when we saw it.
    case pressed(eventTime: Timestamp, callbackTime: Timestamp)
    case released(eventTime: Timestamp, callbackTime: Timestamp)
    /// Another key was pressed while Fn was held (Fn+F1, Fn+←…) — not a dictation gesture.
    case cancelled
}

/// Listen-only CGEventTap on its own high-priority thread with a run loop, so hotkey latency
/// does not depend on main-thread load. Requires the Input Monitoring permission.
public final class FnKeyMonitor: @unchecked Sendable {
    public static let fnKeyCode: Int64 = 63

    private let continuation: AsyncStream<HotkeyEvent>.Continuation
    public let events: AsyncStream<HotkeyEvent>
    private let state = Mutex(State())
    private var thread: Thread?
    private var tap: CFMachPort?
    private var runLoop: CFRunLoop?

    private struct State {
        var fnDown = false
        var chord = false
    }

    public init() {
        (events, continuation) = AsyncStream<HotkeyEvent>.makeStream(bufferingPolicy: .bufferingNewest(16))
    }

    public static var hasPermission: Bool { CGPreflightListenEventAccess() }

    @discardableResult
    public static func requestPermission() -> Bool { CGRequestListenEventAccess() }

    public func start() throws {
        guard tap == nil else { return }
        let mask = CGEventMask(1 << CGEventType.flagsChanged.rawValue) | CGEventMask(1 << CGEventType.keyDown.rawValue)
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
                                          eventsOfInterest: mask, callback: fnTapCallback, userInfo: refcon) else {
            throw SorokaError.permissionDenied("Input Monitoring")
        }
        self.tap = tap
        let ready = DispatchSemaphore(value: 0)
        let thread = Thread { [weak self] in
            guard let self, let tap = self.tap else { return }
            let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
            self.runLoop = CFRunLoopGetCurrent()
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            self.startHID(on: CFRunLoopGetCurrent())
            ready.signal()
            CFRunLoopRun()
        }
        thread.name = "com.soroka.hotkey"
        thread.qualityOfService = .userInteractive
        thread.start()
        self.thread = thread
        ready.wait()
    }

    public func stop() {
        if let tap { CGEvent.tapEnable(tap: tap, enable: false) }
        if let hidManager { IOHIDManagerClose(hidManager, IOOptionBits(kIOHIDOptionsTypeNone)) }
        hidManager = nil
        if let runLoop { CFRunLoopStop(runLoop) }
        tap = nil
        runLoop = nil
        thread = nil
    }

    fileprivate func handle(type: CGEventType, event: CGEvent) {
        let callbackTime = Timestamp.now()
        switch type {
        case .tapDisabledByTimeout, .tapDisabledByUserInput:
            hotkeyLog.error("event tap disabled (\(type.rawValue)), re-enabling")
            if let tap { CGEvent.tapEnable(tap: tap, enable: true) }
        case .keyDown:
            let cancel = state.withLock { s -> Bool in
                guard s.fnDown, !s.chord else { return false }
                s.chord = true
                return true
            }
            if cancel { continuation.yield(.cancelled) }
        case .flagsChanged:
            guard event.getIntegerValueField(.keyboardEventKeycode) == Self.fnKeyCode else { return }
            fnChanged(down: event.flags.contains(.maskSecondaryFn),
                      eventTime: Timestamp.fromEventTimestamp(event.timestamp, fallback: callbackTime), callbackTime: callbackTime)
        default:
            break
        }
    }

    /// Fn state from either source (event tap or HID); duplicates are ignored, so both can be active.
    fileprivate func fnChanged(down: Bool, eventTime: Timestamp, callbackTime: Timestamp) {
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
    /// Covered by the same Input Monitoring permission; non-seizing, other apps still get the key.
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
        let eventTime = Timestamp.fromAbsolute(IOHIDValueGetTimeStamp(value), fallback: callbackTime)
        fnChanged(down: IOHIDValueGetIntegerValue(value) != 0, eventTime: eventTime, callbackTime: callbackTime)
    }
}

private func fnHIDCallback(context: UnsafeMutableRawPointer?, result: IOReturn, sender: UnsafeMutableRawPointer?,
                           value: IOHIDValue) {
    guard let context else { return }
    Unmanaged<FnKeyMonitor>.fromOpaque(context).takeUnretainedValue().handleHID(value)
}

private let hotkeyLog = Logger(subsystem: "com.soroka.app", category: "hotkey")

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
        fromAbsolute(UInt64(Double(nanoseconds) / nanosPerTick), fallback: fallback)
    }

    /// Mach absolute ticks → continuous timestamp, or `fallback` unless it lies 0…1 s before `fallback`.
    static func fromAbsolute(_ absoluteTicks: UInt64, fallback: Timestamp) -> Timestamp {
        let candidate = Timestamp.fromAbsolute(absoluteTicks)
        return (0...1_000).contains(candidate.milliseconds(to: fallback)) ? candidate : fallback
    }
}
