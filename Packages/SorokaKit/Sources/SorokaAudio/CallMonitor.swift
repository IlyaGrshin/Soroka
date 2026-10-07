import CoreAudio
import Foundation
import os
import SorokaCore
import SorokaMetrics

/// A Core Audio process object as the call detector sees it.
public struct AudioProcessSnapshot: Sendable, Hashable {
    public var object: AudioObjectID
    public var bundleID: String?
    public var pid: pid_t
    public var isRunningInput: Bool

    public init(object: AudioObjectID, bundleID: String?, pid: pid_t, isRunningInput: Bool) {
        self.object = object
        self.bundleID = bundleID
        self.pid = pid
        self.isRunningInput = isRunningInput
    }
}

/// The HAL properties the monitor listens to.
public enum AudioProcessProperty: Hashable, Sendable {
    /// `kAudioHardwarePropertyProcessObjectList` on the system object: audio processes appeared or went away.
    case processList
    /// `kAudioHardwarePropertyServiceRestarted`: coreaudiod restarted, every process object is new.
    case serviceRestarted
    /// `kAudioProcessPropertyIsRunningInput` of one process object: it started or stopped using the microphone.
    case runningInput(AudioObjectID)
}

/// A registered property listener; `cancel()` removes it (idempotent).
public protocol AudioListenerToken: AnyObject, Sendable {
    func cancel()
}

/// Where the monitor reads audio processes and registers listeners (Core Audio HAL; a fake in tests).
public protocol AudioProcessSource: Sendable {
    func processObjects() -> [AudioObjectID]
    func bundleID(_ object: AudioObjectID) -> String?
    func pid(_ object: AudioObjectID) -> pid_t
    func isRunningInput(_ object: AudioObjectID) -> Bool
    /// Calls `handler` on `queue` whenever `property` changes; nil if the listener could not be added.
    func listen(_ property: AudioProcessProperty, queue: DispatchQueue,
                _ handler: @escaping @Sendable () -> Void) -> (any AudioListenerToken)?
}

extension CallDetector {
    /// Whether a process of `bundleID` can be a call (`knownApps`, browser helpers included by prefix).
    public static func isCallApp(_ bundleID: String?) -> Bool {
        guard let bundleID else { return false }
        return knownApps.contains { bundleID.hasPrefix($0) }
    }

    /// The call among `processes`: the first call app process running audio input (same rule as `activeCalls()`).
    public static func firstCall(in processes: [AudioProcessSnapshot]) -> ActiveCall? {
        processes.first { $0.isRunningInput && isCallApp($0.bundleID) }
            .map { ActiveCall(bundleID: $0.bundleID ?? "", pid: $0.pid) }
    }
}

/// Event-driven call detection: Core Audio tells us when audio processes come and go
/// (`kAudioHardwarePropertyProcessObjectList`) and when a call app's process starts or stops using the microphone
/// (`kAudioProcessPropertyIsRunningInput`, listened to only on call app processes). Bursts of events are coalesced
/// into one rescan `debounce` after the first one; `onChange` gets the current call (nil: none) on start and
/// whenever it changes, on the monitor's private serial queue. Nothing runs while nothing changes.
public final class CallMonitor: @unchecked Sendable {
    public typealias Handler = @Sendable (CallDetector.ActiveCall?) -> Void

    private let source: any AudioProcessSource
    private let queue: DispatchQueue
    private let debounce: DispatchTimeInterval
    // Queue-confined state (`queue`), or touched in deinit when no block can still reach `self`.
    private var handler: Handler?
    private var systemTokens: [any AudioListenerToken] = []
    private var processTokens: [AudioObjectID: any AudioListenerToken] = [:]
    /// Bundle IDs read once per process object (a nil answer is asked again at the next scan).
    private var bundles: [AudioObjectID: String] = [:]
    private var scanPending = false
    /// When the first event of the pending burst arrived (detection latency).
    private var burstStarted: Timestamp?
    private var reported: CallDetector.ActiveCall??
    /// Scans performed (tests and the bench count them).
    public private(set) var scans = 0

    public init(source: any AudioProcessSource = HALAudioProcessSource(), debounce: DispatchTimeInterval = .milliseconds(200),
                queue: DispatchQueue = DispatchQueue(label: "com.grshn.soroka.call-monitor", qos: .utility)) {
        self.source = source
        self.debounce = debounce
        self.queue = queue
    }

    /// Starts listening and reports the current call; a running monitor only replaces its handler.
    public func start(_ onChange: @escaping Handler) {
        queue.sync {
            let running = handler != nil
            handler = onChange
            guard !running else { return }
            reported = nil
            for property in [AudioProcessProperty.processList, .serviceRestarted] {
                if let token = source.listen(property, queue: queue, { [weak self] in self?.changed(property) }) {
                    systemTokens.append(token)
                }
            }
            scan()
        }
    }

    /// Removes every listener; no `onChange` is called after this returns. Don't call it from `onChange`.
    public func stop() {
        queue.sync { teardown() }
    }

    /// Rescans now (e.g. the app wants a fresh answer); `onChange` fires only if the call changed.
    public func refresh() {
        queue.async { [weak self] in
            guard let self, handler != nil else { return }
            scan()
        }
    }

    deinit { teardown() }

    private func teardown() {
        handler = nil
        systemTokens.forEach { $0.cancel() }
        systemTokens = []
        processTokens.values.forEach { $0.cancel() }
        processTokens = [:]
        bundles = [:]
        scanPending = false
        burstStarted = nil
    }

    private func changed(_ property: AudioProcessProperty) {
        guard handler != nil else { return } // a block queued before `stop()`
        if property == .serviceRestarted {
            // Every process object was recreated: forget them all, the scan re-registers.
            processTokens.values.forEach { $0.cancel() }
            processTokens = [:]
            bundles = [:]
        }
        if burstStarted == nil { burstStarted = .now() }
        guard !scanPending else { return }
        scanPending = true
        queue.asyncAfter(deadline: .now() + debounce) { [weak self] in
            guard let self, scanPending else { return }
            scanPending = false
            scan()
        }
    }

    /// Reads the process list, listens to the microphone use of call app processes, reports a changed call.
    private func scan() {
        guard let handler else { return }
        scans += 1
        let objects = source.processObjects()
        let alive = Set(objects)
        for (object, token) in processTokens where !alive.contains(object) {
            token.cancel()
            processTokens[object] = nil
        }
        bundles = bundles.filter { alive.contains($0.key) }
        var processes: [AudioProcessSnapshot] = []
        for object in objects {
            let bundle = bundles[object] ?? source.bundleID(object)
            bundles[object] = bundle
            guard CallDetector.isCallApp(bundle) else { continue }
            if processTokens[object] == nil,
               let token = source.listen(.runningInput(object), queue: queue, { [weak self] in self?.changed(.runningInput(object)) }) {
                processTokens[object] = token
            }
            processes.append(AudioProcessSnapshot(object: object, bundleID: bundle, pid: source.pid(object),
                                                  isRunningInput: source.isRunningInput(object)))
        }
        let call = CallDetector.firstCall(in: processes)
        let started = burstStarted
        burstStarted = nil
        guard reported != .some(call) else { return }
        reported = .some(call)
        if let started {
            let ms = started.milliseconds(to: .now())
            PerfRecorder.shared.record("calls.detect_ms", ms)
            let what = call == nil ? "ended" : "detected"
            monitorLog.info("call \(what, privacy: .public) \(ms, format: .fixed(precision: 0), privacy: .public) ms after the Core Audio event")
        }
        handler(call)
    }
}

private let monitorLog = Logger(subsystem: "com.grshn.soroka", category: "calls")

/// `AudioProcessSource` over the Core Audio HAL.
public struct HALAudioProcessSource: AudioProcessSource {
    public init() {}

    public func processObjects() -> [AudioObjectID] { CallDetector.processObjects() }
    public func bundleID(_ object: AudioObjectID) -> String? { CallDetector.string(object, kAudioProcessPropertyBundleID) }
    public func pid(_ object: AudioObjectID) -> pid_t { CallDetector.pid(object) }
    public func isRunningInput(_ object: AudioObjectID) -> Bool { CallDetector.isRunningInput(object) }

    public func listen(_ property: AudioProcessProperty, queue: DispatchQueue,
                       _ handler: @escaping @Sendable () -> Void) -> (any AudioListenerToken)? {
        let (object, selector): (AudioObjectID, AudioObjectPropertySelector) = switch property {
        case .processList: (AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyProcessObjectList)
        case .serviceRestarted: (AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyServiceRestarted)
        case .runningInput(let process): (process, kAudioProcessPropertyIsRunningInput)
        }
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        let block: AudioObjectPropertyListenerBlock = { _, _ in handler() }
        guard AudioObjectAddPropertyListenerBlock(object, &address, queue, block) == noErr else { return nil }
        return HALListenerToken(object: object, address: address, queue: queue, block: block)
    }
}

/// Removal needs the very block and queue that were added.
private final class HALListenerToken: AudioListenerToken, @unchecked Sendable {
    private let object: AudioObjectID
    private let address: AudioObjectPropertyAddress
    private let queue: DispatchQueue
    private let block: AudioObjectPropertyListenerBlock
    private let removed = OSAllocatedUnfairLock(initialState: false)

    init(object: AudioObjectID, address: AudioObjectPropertyAddress, queue: DispatchQueue,
         block: @escaping AudioObjectPropertyListenerBlock) {
        self.object = object
        self.address = address
        self.queue = queue
        self.block = block
    }

    func cancel() {
        guard removed.withLock({ removed in defer { removed = true }; return !removed }) else { return }
        var address = address
        // A process object that already went away returns an error: nothing left to remove.
        _ = AudioObjectRemovePropertyListenerBlock(object, &address, queue, block)
    }

    deinit { cancel() }
}
