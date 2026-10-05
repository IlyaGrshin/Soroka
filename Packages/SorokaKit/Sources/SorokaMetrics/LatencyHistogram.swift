import Foundation

/// Fixed-size log-bucketed histogram (~1% relative precision, 0.01 ms … 10 min).
/// Recording is O(1) with no allocation, so it is safe on hot paths.
public struct LatencyHistogram: Sendable, Codable, Equatable {
    static let minValue = 0.01
    static let growth = 1.01
    static let bucketCount = 1_800
    private static let logGrowth = log(growth)

    public private(set) var counts: [UInt32]
    public private(set) var count: Int = 0
    public private(set) var sum: Double = 0
    public private(set) var min: Double = .infinity
    public private(set) var max: Double = 0

    public init() {
        counts = Array(repeating: 0, count: Self.bucketCount)
    }

    public mutating func record(_ value: Double) {
        guard value.isFinite else { return }
        let v = Swift.max(value, Self.minValue)
        let index = Swift.min(Int(log(v / Self.minValue) / Self.logGrowth), Self.bucketCount - 1)
        counts[index] &+= 1
        count += 1
        sum += value
        min = Swift.min(min, value)
        max = Swift.max(max, value)
    }

    public mutating func merge(_ other: LatencyHistogram) {
        for i in counts.indices { counts[i] &+= other.counts[i] }
        count += other.count
        sum += other.sum
        min = Swift.min(min, other.min)
        max = Swift.max(max, other.max)
    }

    public var mean: Double { count == 0 ? 0 : sum / Double(count) }

    /// Upper edge of the bucket containing the requested quantile, clamped to observed max.
    public func percentile(_ p: Double) -> Double {
        guard count > 0 else { return 0 }
        let target = Swift.max(1, Int((p / 100 * Double(count)).rounded(.up)))
        var seen = 0
        for (i, c) in counts.enumerated() where c > 0 {
            seen += Int(c)
            if seen >= target {
                return Swift.min(Self.minValue * pow(Self.growth, Double(i + 1)), max)
            }
        }
        return max
    }

    public var summary: Summary {
        Summary(count: count, mean: mean, p50: percentile(50), p95: percentile(95),
                p99: percentile(99), min: count == 0 ? 0 : min, max: max)
    }

    public struct Summary: Sendable, Codable, Equatable {
        public var count: Int
        public var mean: Double
        public var p50: Double
        public var p95: Double
        public var p99: Double
        public var min: Double
        public var max: Double
    }
}
