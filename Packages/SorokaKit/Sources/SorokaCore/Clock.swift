import Darwin

/// Monotonic timestamps that keep counting during sleep (`mach_continuous_time`).
/// Used everywhere latency is measured so that numbers from the app, tests and bench are comparable.
public struct Timestamp: Sendable, Hashable, Comparable, Codable {
    public let ticks: UInt64

    public init(ticks: UInt64) { self.ticks = ticks }

    public static func now() -> Timestamp { Timestamp(ticks: mach_continuous_time()) }

    public static func < (lhs: Timestamp, rhs: Timestamp) -> Bool { lhs.ticks < rhs.ticks }

    /// Milliseconds elapsed from `self` to `later` (negative if `later` is earlier).
    public func milliseconds(to later: Timestamp) -> Double {
        let delta = Double(Int64(bitPattern: later.ticks &- ticks))
        return delta * Timestamp.nanosPerTick / 1_000_000
    }

    public var seconds: Double { Double(ticks) * Timestamp.nanosPerTick / 1_000_000_000 }

    public static let nanosPerTick: Double = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return Double(info.numer) / Double(info.denom)
    }()

    /// Converts a `CGEvent.timestamp`/`AudioTimeStamp.mHostTime` (mach_absolute_time ticks) to a continuous timestamp.
    /// Both clocks advance together while awake; the offset is the accumulated sleep time.
    public static func fromAbsolute(_ absoluteTicks: UInt64) -> Timestamp {
        let offset = mach_continuous_time() &- mach_absolute_time()
        return Timestamp(ticks: absoluteTicks &+ offset)
    }
}
