import SorokaCore

/// Per-session record of stage timestamps (one dictation, one live chunk, one model load).
/// A value type passed along the pipeline; cheap to copy, no locking.
public struct TraceContext: Sendable {
    public let sessionID: UInt64
    public private(set) var marks: [Stage: Timestamp] = [:]
    public var labels: [String: String]

    private static let counter = Counter()

    public init(labels: [String: String] = [:]) {
        self.sessionID = TraceContext.counter.next()
        self.labels = labels
        marks.reserveCapacity(12)
    }

    public mutating func mark(_ stage: Stage, at time: Timestamp = .now()) {
        marks[stage] = time
    }

    public func time(of stage: Stage) -> Timestamp? { marks[stage] }

    public func milliseconds(_ metric: Metric) -> Double? {
        guard let (from, to) = metric.interval, let a = marks[from], let b = marks[to] else { return nil }
        return a.milliseconds(to: b)
    }

    /// All interval metrics that can be computed from the recorded marks.
    public var intervals: [Metric: Double] {
        var out: [Metric: Double] = [:]
        for metric in Metric.allCases {
            if let ms = milliseconds(metric) { out[metric] = ms }
        }
        return out
    }
}

import Synchronization

final class Counter: Sendable {
    private let value = Atomic<UInt64>(0)
    func next() -> UInt64 { value.add(1, ordering: .relaxed).newValue }
}
