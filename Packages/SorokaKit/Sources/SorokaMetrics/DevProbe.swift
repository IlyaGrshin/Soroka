import Foundation
import SorokaCore
import Synchronization

/// Developer timeline of one dictation (Debug builds only; Settings → Диагностика → Инструменты разработчика).
///
/// Hooks on the critical path call `DevProbe.mark(…)`. In Release every hook is an empty inlinable function. In Debug
/// with the tools off a hook is one relaxed atomic load; on, it takes an uncontended lock and writes a fixed-size
/// event into a preallocated buffer (no allocation, no text, no audio). The session log is copied out after the last
/// insertion and turned into a waterfall off the critical path.
public enum DevEventKind: UInt8, Sendable, Codable, CaseIterable {
    case fnDown, fnUp
    /// Cold microphone start: `AVAudioEngine.start()` begin/end (only when the input was off).
    case micStartBegin, micStartEnd
    /// Host time of the first IO buffer after a cold start (the first sample that exists).
    case firstIOBuffer
    /// First audio chunk reached the pipeline.
    case firstChunk
    /// VAD transitions: `a` = sample index (speech end: first silent sample, after 0.15 s of silence).
    case speechStart, speechEnd
    /// Segment cut: `a` = segment index, `b` = ASR pass, `c` = flags (1 at release, 2 turn commit),
    /// `value`/`value2` = sample range, `ticks2` = last speech frame processed.
    case segmentCut
    /// ASR pass: `a` = pass id, `b` = kind (0 segment, 1 speculation, 2 live partial), `c` = samples.
    case asrStart
    /// `a` = pass id, `b` = 1 if cancelled/failed.
    case asrEnd
    /// Inside a pass (task-local pass id in `a`): `value` = encoder ms, `value2` = decoder ms.
    case asrCompute
    /// Smart Turn decision: `value` = ms, `value2` = P(complete).
    case turnCheck
    case postProcessed
    /// Partial shown in the overlay/HUD: `a` = stable words, `b` = volatile words, `c` = characters.
    case partialShown
    /// Segment insertion into the field: `a` = segment index, `b` = method (0 AX, 1 pasteboard, 2 in-app).
    case insertStart, insertEnd
    case captureStopped
}

public struct DevEvent: Sendable, Codable, Equatable {
    public var kind: DevEventKind
    public var ticks: UInt64
    public var ticks2: UInt64 = 0
    public var a: Int32 = 0
    public var b: Int32 = 0
    public var c: Int32 = 0
    public var value: Double = 0
    public var value2: Double = 0

    public init(kind: DevEventKind, ticks: UInt64, ticks2: UInt64 = 0, a: Int32 = 0, b: Int32 = 0, c: Int32 = 0,
                value: Double = 0, value2: Double = 0) {
        self.kind = kind
        self.ticks = ticks
        self.ticks2 = ticks2
        self.a = a
        self.b = b
        self.c = c
        self.value = value
        self.value2 = value2
    }

    public var time: Timestamp { Timestamp(ticks: ticks) }
}

/// Events of one session, copied out of the probe.
public struct DevEventLog: Sendable {
    public var events: [DevEvent]
    /// Best estimate of when sample 0 of the captured audio was recorded (min over chunks of arrival − duration).
    public var audioOrigin: Timestamp?
    /// Audio seconds per wall-clock second (1 live; the bench replays files faster with `--speed`).
    public var audioSpeed: Double
    public var dropped: Int

    public init(events: [DevEvent], audioOrigin: Timestamp?, audioSpeed: Double = 1, dropped: Int) {
        self.events = events
        self.audioOrigin = audioOrigin
        self.audioSpeed = audioSpeed
        self.dropped = dropped
    }

    /// Audio sample index → wall-clock ms after `audioOrigin`.
    public func audioMilliseconds(ofSample sample: Double) -> Double { sample / 16 / audioSpeed }

    public func first(_ kind: DevEventKind) -> DevEvent? { events.first { $0.kind == kind } }
    public func all(_ kind: DevEventKind) -> [DevEvent] { events.filter { $0.kind == kind } }
}

/// A model load seen by `CoreAIRunner` (Debug builds): where it came from and how long it took.
public struct DevModelLoad: Sendable, Identifiable, Codable {
    public var id = UUID()
    public var model: String
    public var computeUnit: String
    /// `aot` / `aotCache` / `cache` / `jit`, `+cpuBridge` while the ANE compiles, `aneReady` on hand-over.
    public var source: String
    public var milliseconds: Double
    public var date = Date()
}

#if DEBUG
public enum DevProbe {
    /// Event slots per session; a 60 s dictation with live partials needs ~600.
    public static let capacity = 8_192

    private final class Storage: Sendable {
        let enabled = Atomic<Bool>(false)
        let active = Atomic<Bool>(false)
        let pass = Atomic<Int32>(0)
        let buffer = Mutex(Buffer())
        let models = Mutex<[DevModelLoad]>([])
    }

    private struct Buffer: ~Copyable {
        var events: [DevEvent]
        var count = 0
        var dropped = 0
        var originTicks: UInt64 = .max
        var audioSpeed: Double = 1

        init() {
            events = [DevEvent](repeating: DevEvent(kind: .fnDown, ticks: 0), count: DevProbe.capacity)
        }
    }

    private static let storage = Storage()

    @TaskLocal public static var currentPass: Int32 = -1

    /// Developer tools switched on (Settings). Off: hooks cost one atomic load.
    public static var isEnabled: Bool { storage.enabled.load(ordering: .relaxed) }
    public static func setEnabled(_ on: Bool) {
        storage.enabled.store(on, ordering: .relaxed)
        if !on { storage.active.store(false, ordering: .relaxed) }
    }

    /// Recording into the session buffer (between `beginSession` and `endSession`).
    @inline(__always) public static var isRecording: Bool { storage.active.load(ordering: .relaxed) }

    /// Clears the buffer and starts recording (Fn down). No-op while the tools are off.
    /// `audioSpeed`: audio seconds per wall-clock second (bench replay with `--speed`).
    public static func beginSession(audioSpeed: Double = 1) {
        guard isEnabled else { return }
        storage.buffer.withLock {
            $0.count = 0
            $0.dropped = 0
            $0.originTicks = .max
            $0.audioSpeed = audioSpeed
        }
        storage.active.store(true, ordering: .relaxed)
    }

    /// Stops recording and copies the session's events out (call off the hot path).
    public static func endSession() -> DevEventLog? {
        guard storage.active.exchange(false, ordering: .relaxed) else { return nil }
        return storage.buffer.withLock {
            DevEventLog(events: Array($0.events[0..<$0.count]),
                        audioOrigin: $0.originTicks == .max ? nil : Timestamp(ticks: $0.originTicks),
                        audioSpeed: $0.audioSpeed, dropped: $0.dropped)
        }
    }

    /// Records one event (no allocation). `at` defaults to now.
    @inline(__always)
    public static func mark(_ kind: DevEventKind, at time: Timestamp? = nil, ticks2: UInt64 = 0,
                            a: Int = 0, b: Int = 0, c: Int = 0, value: Double = 0, value2: Double = 0) {
        guard isRecording else { return }
        record(DevEvent(kind: kind, ticks: (time ?? .now()).ticks, ticks2: ticks2, a: Int32(truncatingIfNeeded: a),
                        b: Int32(truncatingIfNeeded: b), c: Int32(truncatingIfNeeded: c), value: value, value2: value2))
    }

    private static func record(_ event: DevEvent) {
        storage.buffer.withLock {
            guard $0.count < DevProbe.capacity else {
                $0.dropped += 1
                return
            }
            $0.events[$0.count] = event
            $0.count += 1
        }
    }

    /// Audio clock: a chunk ending at `endSample` arrived now → sample 0 was recorded no later than
    /// now − end / (16 kHz × audio speed).
    @inline(__always)
    public static func audioArrived(endSample: Int) {
        guard isRecording else { return }
        let now = mach_continuous_time()
        storage.buffer.withLock {
            let back = UInt64(Double(endSample) / 16_000 / $0.audioSpeed * 1_000_000_000 / Timestamp.nanosPerTick)
            guard now > back else { return }
            $0.originTicks = Swift.min($0.originTicks, now - back)
        }
    }

    /// A new ASR pass id (0 while not recording).
    @inline(__always)
    public static func nextPass() -> Int32 {
        guard isRecording else { return 0 }
        return storage.pass.add(1, ordering: .relaxed).newValue
    }

    /// Runs an ASR pass with its id visible to the engine (`asrCompute`).
    @inline(__always)
    public static func withPass<T: Sendable>(_ pass: Int32, _ body: () async throws -> T) async rethrows -> T {
        guard pass != 0 else { return try await body() }
        return try await $currentPass.withValue(pass) { try await body() }
    }

    /// Engines report encoder/decoder time of the current pass.
    @inline(__always)
    public static func asrCompute(encoderMs: Double, decoderMs: Double) {
        guard isRecording else { return }
        let pass = currentPass
        guard pass > 0 else { return }
        mark(.asrCompute, a: Int(pass), value: encoderMs, value2: decoderMs)
    }

    /// `CoreAIRunner` loads (always kept in Debug builds; a handful per launch).
    public static func modelLoaded(_ model: String, computeUnit: String, source: String, milliseconds: Double) {
        storage.models.withLock {
            $0.append(DevModelLoad(model: model, computeUnit: computeUnit, source: source, milliseconds: milliseconds))
            if $0.count > 200 { $0.removeFirst($0.count - 200) }
        }
    }

    public static var modelLoads: [DevModelLoad] { storage.models.withLock { $0 } }
}
#else
/// Release: every hook is empty and compiles away.
public enum DevProbe {
    public static var isEnabled: Bool { false }
    public static func setEnabled(_ on: Bool) {}
    @inlinable public static var isRecording: Bool { false }
    public static func beginSession(audioSpeed: Double = 1) {}
    public static func endSession() -> DevEventLog? { nil }
    @inlinable @inline(__always)
    public static func mark(_ kind: DevEventKind, at time: Timestamp? = nil, ticks2: UInt64 = 0,
                            a: Int = 0, b: Int = 0, c: Int = 0, value: Double = 0, value2: Double = 0) {}
    @inlinable @inline(__always) public static func audioArrived(endSample: Int) {}
    @inlinable @inline(__always) public static func nextPass() -> Int32 { 0 }
    @inlinable @inline(__always)
    public static func withPass<T: Sendable>(_ pass: Int32, _ body: () async throws -> T) async rethrows -> T {
        try await body()
    }
    @inlinable @inline(__always) public static func asrCompute(encoderMs: Double, decoderMs: Double) {}
    @inlinable public static func modelLoaded(_ model: String, computeUnit: String, source: String, milliseconds: Double) {}
    public static var modelLoads: [DevModelLoad] { [] }
}
#endif
