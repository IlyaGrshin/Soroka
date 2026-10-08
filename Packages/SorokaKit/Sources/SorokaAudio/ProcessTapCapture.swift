@preconcurrency import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation
import os
import Synchronization
import SorokaCore

/// Audio of other apps via Core Audio process taps (macOS 14.2+): a private tap on the target processes, wrapped in a
/// private aggregate device whose IO proc copies frames into a lock-free ring (real-time thread, no allocation).
/// Delivered as 16 kHz mono like the microphone, so call pipelines treat both streams the same way.
/// Requires the "Audio Capture" permission (`NSAudioCaptureUsageDescription`).
public final class ProcessTapCapture: AudioSource, @unchecked Sendable {
    /// Processes to capture; empty = all system audio except this app (browsers play call audio from
    /// helper processes other than the one holding the microphone).
    public let processIDs: [pid_t]
    /// macOS 26+: capture by bundle IDs (all matching processes, re-attached if they restart) — used for browsers,
    /// whose call audio comes from helper / WebKit processes.
    public let bundleIDs: [String]
    /// The tap, its aggregate device and IO proc (Core Audio objects to destroy), under one lock.
    private let device = Mutex(Device())
    private struct Device {
        var tapID = AudioObjectID(kAudioObjectUnknown)
        var aggregateID = AudioObjectID(kAudioObjectUnknown)
        var ioProc: AudioDeviceIOProcID?
        var drainer: RingDrainer?
    }
    /// IO callbacks so far (diagnostics: zero means the aggregate device never ran).
    public let ioCallbacks = CallbackCounter()
    private let capture = Mutex<RingCapture?>(nil)

    public init(processIDs: [pid_t], bundleIDs: [String] = []) {
        self.processIDs = processIDs
        self.bundleIDs = bundleIDs
    }

    /// A tap left running (a capture that failed half-way, an owner that never stopped it) would keep the system
    /// audio capture indicator on.
    deinit {
        device.withLock { Self.stopTap(&$0) }
    }

    public func startCapture() async throws -> AsyncStream<AudioChunk> {
        let drainer = try device.withLock { d in
            if d.drainer == nil {
                do {
                    try startTap(&d)
                } catch {
                    Self.stopTap(&d) // whatever was created before the failure
                    throw error
                }
            }
            guard let drainer = d.drainer else { throw SorokaError.audio("process tap not started") }
            return drainer
        }
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        let running = RingCapture(drainer: drainer, continuation: continuation)
        capture.withLock { $0 = running }
        running.start(pollInterval: .milliseconds(20))
        return stream
    }

    /// Stops delivery (after a final drain) and destroys the tap; also cleans up a tap whose capture never started.
    public func stopCapture() async {
        if let running = capture.withLock({ $0 }), await running.stop() {
            capture.withLock { if $0 === running { $0 = nil } }
        }
        device.withLock { Self.stopTap(&$0) }
    }

    // MARK: - Core Audio plumbing

    /// Caller holds `device`; on a throw the caller destroys what was created (`stopTap`).
    private func startTap(_ d: inout Device) throws {
        guard d.tapID == kAudioObjectUnknown else { return }
        let description: CATapDescription
        // Before macOS 26 there is no bundle-ID tap: the diagnostic `captionsBundleTap` falls back to the global tap.
        if !bundleIDs.isEmpty, #available(macOS 26, *) {
            description = CATapDescription(stereoMixdownOfProcesses: [])
            description.bundleIDs = bundleIDs
            description.isProcessRestoreEnabled = true
        } else if processIDs.isEmpty {
            let own = (try? Self.processObject(getpid())).map { [$0] } ?? []
            description = CATapDescription(stereoGlobalTapButExcludeProcesses: own)
        } else {
            description = CATapDescription(stereoMixdownOfProcesses: try processIDs.map(Self.processObject))
        }
        description.uuid = UUID()
        description.muteBehavior = .unmuted
        description.isPrivate = true
        var tap = AudioObjectID(kAudioObjectUnknown)
        try check(AudioHardwareCreateProcessTap(description, &tap), "create process tap")
        d.tapID = tap

        let outputUID = try Self.defaultOutputUID()
        let aggregate: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Soroka Call Tap",
            kAudioAggregateDeviceUIDKey: "com.grshn.soroka.calltap.\(UUID().uuidString)",
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
            kAudioAggregateDeviceTapListKey: [[kAudioSubTapDriftCompensationKey: true,
                                               kAudioSubTapUIDKey: description.uuid.uuidString]],
        ]
        var device = AudioObjectID(kAudioObjectUnknown)
        try check(AudioHardwareCreateAggregateDevice(aggregate as CFDictionary, &device), "create aggregate device")
        d.aggregateID = device

        var format = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioTapPropertyFormat, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        try check(AudioObjectGetPropertyData(tap, &address, 0, nil, &size, &format), "read tap format")
        let channels = max(Int(format.mChannelsPerFrame), 1)
        tapLog.info("tap format \(format.mSampleRate) Hz × \(format.mChannelsPerFrame) ch, output \(outputUID, privacy: .public)")
        let ring = AudioRingBuffer(capacity: Int(format.mSampleRate) * 30 * channels)
        let drainer = RingDrainer(ring: ring, resampler: try StreamingResampler(inputRate: format.mSampleRate), channels: channels)

        var proc: AudioDeviceIOProcID?
        let callbacks = ioCallbacks
        try check(AudioDeviceCreateIOProcIDWithBlock(&proc, device, nil) { _, inputData, _, _, _ in
            callbacks.value.add(1, ordering: .relaxed)
            // Real-time thread: copy interleaved float frames into the ring.
            let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputData))
            for buffer in buffers {
                guard let data = buffer.mData else { continue }
                let count = Int(buffer.mDataByteSize) / MemoryLayout<Float>.size
                ring.write(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Float.self), count: count))
            }
        }, "create IO proc")
        d.ioProc = proc
        try check(AudioDeviceStart(device, proc), "start aggregate device")
        d.drainer = drainer
    }

    /// Destroys the IO proc, aggregate device and tap (whichever exist). Caller holds `device`.
    private static func stopTap(_ d: inout Device) {
        if d.aggregateID != kAudioObjectUnknown {
            if let ioProc = d.ioProc {
                AudioDeviceStop(d.aggregateID, ioProc)
                AudioDeviceDestroyIOProcID(d.aggregateID, ioProc)
            }
            AudioHardwareDestroyAggregateDevice(d.aggregateID)
        }
        if d.tapID != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(d.tapID) }
        d.ioProc = nil
        d.drainer = nil
        d.aggregateID = AudioObjectID(kAudioObjectUnknown)
        d.tapID = AudioObjectID(kAudioObjectUnknown)
    }

    private func check(_ status: OSStatus, _ what: String) throws {
        if status != noErr { tapLog.error("\(what, privacy: .public): OSStatus \(status)") }
        guard status == noErr else { throw SorokaError.audio("\(what): OSStatus \(status)") }
    }

    static func processObject(_ pid: pid_t) throws -> AudioObjectID {
        var pid = pid
        var object = AudioObjectID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address,
                                                UInt32(MemoryLayout<pid_t>.size), &pid, &size, &object)
        guard status == noErr, object != kAudioObjectUnknown else {
            throw SorokaError.audio("process \(pid) has no audio object (status \(status))")
        }
        return object
    }

    static func defaultOutputUID() throws -> String {
        var device = AudioObjectID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultSystemOutputDevice,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &device) == noErr else {
            throw SorokaError.audio("no default output device")
        }
        var uid: Unmanaged<CFString>?
        size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        address.mSelector = kAudioDevicePropertyDeviceUID
        guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &uid) == noErr, let uid else {
            throw SorokaError.audio("cannot read output device UID")
        }
        return uid.takeRetainedValue() as String
    }
}

/// Detects calls: a known conferencing app whose audio process is using the microphone.
public enum CallDetector {
    public struct ActiveCall: Sendable, Hashable {
        public var bundleID: String
        public var pid: pid_t

        public init(bundleID: String, pid: pid_t) {
            self.bundleID = bundleID
            self.pid = pid
        }
    }

    /// Browsers: call audio comes from helper processes → capture all system audio (except Soroka) instead of one PID.
    public static let browsers = ["com.google.Chrome", "com.apple.Safari", "company.thebrowser.Browser", "org.mozilla.firefox",
                                  "com.apple.WebKit"]

    public static func isBrowser(_ bundleID: String) -> Bool { browsers.contains { bundleID.hasPrefix($0) } }

    /// Bundle IDs of running audio processes that belong to the browser of `bundleID` (main app, helpers,
    /// and WebKit processes for Safari) — the set to tap for a browser call.
    public static func browserAudioBundleIDs(for bundleID: String) -> [String] {
        let family = browsers.first { bundleID.hasPrefix($0) } ?? bundleID
        let prefixes = family == "com.apple.Safari" ? [family, "com.apple.WebKit"] : [family]
        let ids = processObjects().compactMap { string($0, kAudioProcessPropertyBundleID) }
            .filter { id in prefixes.contains { id.hasPrefix($0) } }
        return Array(Set(ids)).sorted()
    }

    /// Bundle-ID prefixes of apps treated as calls (browsers count only while capturing the mic, e.g. Meet).
    public static let knownApps = [
        "us.zoom.xos", "com.microsoft.teams", "com.microsoft.teams2", "ru.keepcoder.Telegram", "com.tdesktop.Telegram",
        "com.apple.FaceTime", "com.tinyspeck.slackmacgap", "com.google.Chrome", "com.apple.Safari", "company.thebrowser.Browser",
        "org.mozilla.firefox", "com.hnc.Discord", "com.skype.skype", "ru.yandex.desktop.telemost",
    ]

    /// Processes from `knownApps` currently running audio input (one Core Audio scan; the app listens for changes
    /// with `CallMonitor` instead of polling this).
    public static func activeCalls() -> [ActiveCall] {
        processObjects().compactMap { object in
            guard isRunningInput(object), let bundle = string(object, kAudioProcessPropertyBundleID),
                  isCallApp(bundle) else { return nil }
            return ActiveCall(bundleID: bundle, pid: pid(object))
        }
    }

    /// Apps currently playing audio (for recording something that isn't a call, e.g. a video in a browser).
    /// One entry per app: helper processes (Chrome/WebKit) are folded into their browser.
    public static func playingApps(excluding excludedPID: pid_t = getpid()) -> [ActiveCall] {
        var seen = Set<String>()
        return processObjects().compactMap { object -> ActiveCall? in
            guard isRunningOutput(object), let bundle = string(object, kAudioProcessPropertyBundleID) else { return nil }
            let pid = pid(object)
            guard pid != excludedPID else { return nil }
            let key = browsers.first { bundle.hasPrefix($0) }.map { $0 == "com.apple.WebKit" ? "com.apple.Safari" : $0 } ?? bundle
            guard seen.insert(key).inserted else { return nil }
            return ActiveCall(bundleID: key, pid: pid)
        }
    }

    static func isRunningOutput(_ object: AudioObjectID) -> Bool {
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioProcessPropertyIsRunningOutput,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr && value != 0
    }

    static func processObjects() -> [AudioObjectID] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyProcessObjectList,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr else { return [] }
        var objects = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &objects) == noErr else { return [] }
        return objects
    }

    static func isRunningInput(_ object: AudioObjectID) -> Bool {
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioProcessPropertyIsRunningInput,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr && value != 0
    }

    static func pid(_ object: AudioObjectID) -> pid_t {
        var value: pid_t = 0
        var size = UInt32(MemoryLayout<pid_t>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioProcessPropertyPID,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        _ = AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value)
        return value
    }

    static func string(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr, let value else { return nil }
        return value.takeRetainedValue() as String
    }
}

private let tapLog = Logger(subsystem: "com.grshn.soroka", category: "tap")

/// Real-time-safe counter shared with an IO proc.
public final class CallbackCounter: Sendable {
    public let value = Atomic<Int>(0)
    public var count: Int { value.load(ordering: .relaxed) }
}
