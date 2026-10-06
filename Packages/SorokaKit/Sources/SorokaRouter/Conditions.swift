import Dispatch
import Foundation
import IOKit.ps
import notify
import Synchronization

/// Runtime condition of a routing cell. Several can hold at once; the router uses the most constraining one that
/// has a cell (`priority`), else `normal`.
public enum RouteCondition: String, Sendable, Codable, CaseIterable, Hashable {
    case normal
    /// On battery or Low Power Mode.
    case lowPower
    /// `ProcessInfo.thermalState` ≥ `.serious`.
    case hot
    /// Memory pressure warning or critical.
    case lowMemory

    /// Most constraining first (`normal` is the implicit last resort).
    public static let priority: [Self] = [.lowMemory, .hot, .lowPower]

    public var title: String {
        switch self {
        case .normal: String(localized: "обычный режим", bundle: .module, comment: "Device condition for model routing")
        case .lowPower: String(localized: "экономия энергии", bundle: .module, comment: "Device condition for model routing: on battery or Low Power Mode")
        case .hot: String(localized: "перегрев", bundle: .module, comment: "Device condition for model routing")
        case .lowMemory: String(localized: "мало памяти", bundle: .module, comment: "Device condition for model routing")
        }
    }
}

/// Raw machine state the conditions are derived from.
public struct RuntimeConditions: Sendable, Hashable {
    public enum Thermal: Int, Sendable, Comparable {
        case nominal, fair, serious, critical

        public init(_ state: ProcessInfo.ThermalState) {
            switch state {
            case .nominal: self = .nominal
            case .fair: self = .fair
            case .serious: self = .serious
            case .critical: self = .critical
            @unknown default: self = .critical
            }
        }

        public static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }
    }

    public enum MemoryPressure: Int, Sendable, Comparable {
        case normal, warning, critical

        public static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }
    }

    public var onBattery = false
    public var lowPowerMode = false
    public var thermal = Thermal.nominal
    public var memory = MemoryPressure.normal
    /// `SOROKA_CONDITIONS=hot,lowMemory` (development): conditions forced on top of the measured ones.
    public var forced: Set<RouteCondition> = []

    public init(onBattery: Bool = false, lowPowerMode: Bool = false, thermal: Thermal = .nominal,
                memory: MemoryPressure = .normal, forced: Set<RouteCondition> = []) {
        self.onBattery = onBattery
        self.lowPowerMode = lowPowerMode
        self.thermal = thermal
        self.memory = memory
        self.forced = forced
    }

    /// Conditions in effect (without `normal`).
    public var active: Set<RouteCondition> {
        var out = forced.subtracting([.normal])
        if onBattery || lowPowerMode { out.insert(.lowPower) }
        if thermal >= .serious { out.insert(.hot) }
        if memory >= .warning { out.insert(.lowMemory) }
        return out
    }

    /// Power, Low Power Mode and thermal state now; `memory` is not observable by polling (pass the last
    /// `DispatchSource` memory pressure event).
    public static func sample(memory: MemoryPressure = .normal) -> Self {
        let info = ProcessInfo.processInfo
        let forced = Set((info.environment["SOROKA_CONDITIONS"] ?? "").split(separator: ",")
            .compactMap { RouteCondition(rawValue: $0.trimmingCharacters(in: .whitespaces)) })
        return Self(onBattery: isOnBattery(), lowPowerMode: info.isLowPowerModeEnabled,
                                 thermal: Thermal(info.thermalState), memory: memory, forced: forced)
    }

    /// The Mac draws from its battery (IOKit power sources).
    public static func isOnBattery() -> Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else { return false }
        return (type as String) == kIOPSBatteryPowerValue
    }
}

/// Keeps a condition in effect for `recovery` seconds after it clears, so a thermal or power state flapping at the
/// threshold doesn't swap models back and forth. Entering a condition takes effect at once.
public struct ConditionHysteresis: Sendable {
    public var recovery: TimeInterval
    private var lastSeen: [RouteCondition: TimeInterval] = [:]

    public init(recovery: TimeInterval) { self.recovery = recovery }

    public mutating func update(_ raw: Set<RouteCondition>, now: TimeInterval) -> Set<RouteCondition> {
        for condition in raw { lastSeen[condition] = now }
        lastSeen = lastSeen.filter { now - $0.value < recovery }
        return Set(lastSeen.keys)
    }

    /// When the earliest held (no longer raw) condition expires, if any.
    public func nextExpiry(raw: Set<RouteCondition>) -> TimeInterval? {
        lastSeen.filter { !raw.contains($0.key) }.map { $0.value + recovery }.min()
    }
}

/// Watches power source, Low Power Mode, thermal state and memory pressure and publishes the routing conditions in
/// effect. `updates()` streams them to any number of consumers (each gets the current value first).
public final class ConditionMonitor: Sendable {
    private struct State {
        var raw = RuntimeConditions()
        var effective: Set<RouteCondition> = []
        var memory = RuntimeConditions.MemoryPressure.normal
        var hysteresis: ConditionHysteresis
        var subscribers: [UUID: AsyncStream<Set<RouteCondition>>.Continuation] = [:]
        var expiryScheduled: TimeInterval?
        // periphery:ignore - owns the system observers until deinit
        var registrations: Registrations?
    }

    /// System observers, created once and torn down in `deinit`.
    private final class Registrations: @unchecked Sendable {
        let observers: [any NSObjectProtocol]
        let memorySource: any DispatchSourceMemoryPressure
        let notifyToken: Int32

        init(observers: [any NSObjectProtocol], memorySource: any DispatchSourceMemoryPressure, notifyToken: Int32) {
            self.observers = observers
            self.memorySource = memorySource
            self.notifyToken = notifyToken
        }

        deinit {
            for observer in observers { NotificationCenter.default.removeObserver(observer) }
            memorySource.cancel()
            if notifyToken != NOTIFY_TOKEN_INVALID { notify_cancel(notifyToken) }
        }
    }

    private let state: Mutex<State>
    private let queue = DispatchQueue(label: "soroka.router.conditions", qos: .utility)
    private let sampler: @Sendable (RuntimeConditions.MemoryPressure) -> RuntimeConditions
    private let clock: @Sendable () -> TimeInterval

    /// - Parameters:
    ///   - recovery: seconds a cleared condition stays in effect.
    ///   - observe: register for system notifications (false in tests: call `refresh()` instead).
    ///   - sampler / clock: injectable for tests.
    public init(recovery: TimeInterval = 60, observe: Bool = true,
                sampler: @escaping @Sendable (RuntimeConditions.MemoryPressure) -> RuntimeConditions = { RuntimeConditions.sample(memory: $0) },
                clock: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }) {
        self.sampler = sampler
        self.clock = clock
        state = Mutex(State(hysteresis: ConditionHysteresis(recovery: recovery)))
        refresh()
        if observe { startObserving() }
    }

    deinit {
        state.withLock { s in
            s.registrations = nil
            for continuation in s.subscribers.values { continuation.finish() }
        }
    }

    /// Conditions in effect now (with hysteresis).
    public var conditions: Set<RouteCondition> { state.withLock { $0.effective } }

    /// The last measured machine state (without hysteresis).
    public var snapshot: RuntimeConditions { state.withLock { $0.raw } }

    /// Current conditions, then every change.
    public func updates() -> AsyncStream<Set<RouteCondition>> {
        let (stream, continuation) = AsyncStream.makeStream(of: Set<RouteCondition>.self, bufferingPolicy: .bufferingNewest(1))
        let id = UUID()
        let current = state.withLock { s in
            s.subscribers[id] = continuation
            return s.effective
        }
        continuation.yield(current)
        continuation.onTermination = { [weak self] _ in
            _ = self?.state.withLock { $0.subscribers.removeValue(forKey: id) }
        }
        return stream
    }

    /// Re-samples the machine state and publishes a change.
    public func refresh() {
        let memory = state.withLock { $0.memory }
        let raw = sampler(memory)
        let now = clock()
        let (changed, effective, subscribers, expiry) = state.withLock { s in
            s.raw = raw
            let active = raw.active
            let effective = s.hysteresis.update(active, now: now)
            let changed = effective != s.effective
            s.effective = effective
            var expiry: TimeInterval?
            if let next = s.hysteresis.nextExpiry(raw: active), s.expiryScheduled != next {
                s.expiryScheduled = next
                expiry = next
            }
            return (changed, effective, Array(s.subscribers.values), expiry)
        }
        if changed { for continuation in subscribers { continuation.yield(effective) } }
        if let expiry {
            queue.asyncAfter(deadline: .now() + max(0, expiry - now) + 0.05) { [weak self] in
                self?.state.withLock { $0.expiryScheduled = nil }
                self?.refresh()
            }
        }
    }

    /// Memory pressure as delivered by the dispatch source (tests call this directly).
    public func memoryPressureChanged(_ pressure: RuntimeConditions.MemoryPressure) {
        state.withLock { $0.memory = pressure }
        refresh()
    }

    private func startObserving() {
        let center = NotificationCenter.default
        let names: [Notification.Name] = [ProcessInfo.thermalStateDidChangeNotification, .NSProcessInfoPowerStateDidChange]
        let observers = names.map { name in
            center.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in self?.refresh() }
        }
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: queue)
        source.setEventHandler { [weak self, weak source] in
            guard let event = source?.data else { return }
            let pressure: RuntimeConditions.MemoryPressure =
                event.contains(.critical) ? .critical : event.contains(.warning) ? .warning : .normal
            self?.memoryPressureChanged(pressure)
        }
        source.activate()
        // Power source changes (AC ↔ battery): kIOPSNotifyPowerSource.
        var token: Int32 = NOTIFY_TOKEN_INVALID
        notify_register_dispatch("com.apple.system.powersources.source", &token, queue) { [weak self] _ in self?.refresh() }
        let registrations = Registrations(observers: observers, memorySource: source, notifyToken: token)
        state.withLock { $0.registrations = registrations }
    }
}
