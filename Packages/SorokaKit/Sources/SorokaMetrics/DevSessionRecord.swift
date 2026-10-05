import Foundation

/// One bar of a developer waterfall, in ms from the session start (Fn down for dictation).
public struct DevSpan: Sendable, Codable, Hashable {
    public var lane: String
    public var label: String
    public var start: Double
    public var end: Double

    public init(lane: String, label: String, start: Double, end: Double) {
        self.lane = lane
        self.label = label
        self.start = start
        self.end = max(start, end)
    }
}

/// An instant on the waterfall (partial update, post-processing done …): `value`/`value2` are kind-specific sizes.
public struct DevPoint: Sendable, Codable, Hashable {
    public var lane: String
    public var label: String
    public var t: Double
    public var value: Double
    public var value2: Double

    public init(lane: String, label: String, t: Double, value: Double = 0, value2: Double = 0) {
        self.lane = lane
        self.label = label
        self.t = t
        self.value = value
        self.value2 = value2
    }
}

/// One line of the developer journal (`Soroka-Dev/journal/YYYY-MM-DD.jsonl`): metrics only — never text or audio.
/// `metrics` are per-session scalars, `samples` per-event values (pooled across sessions for P50/P95).
public struct DevSessionRecord: Sendable, Codable, Identifiable {
    public var id: String
    /// `dictation`, `captions`, `call`.
    public var kind: String
    public var date: Date
    public var labels: [String: String]
    public var metrics: [String: Double]
    public var samples: [String: [Double]]
    public var spans: [DevSpan]
    public var points: [DevPoint]

    public init(id: String = UUID().uuidString, kind: String, date: Date = Date(), labels: [String: String] = [:],
                metrics: [String: Double] = [:], samples: [String: [Double]] = [:], spans: [DevSpan] = [],
                points: [DevPoint] = []) {
        self.id = id
        self.kind = kind
        self.date = date
        self.labels = labels
        self.metrics = metrics
        self.samples = samples
        self.spans = spans
        self.points = points
    }

    /// Every value recorded under `key` (the scalar or the per-event list).
    public func values(_ key: String) -> [Double] {
        if let list = samples[key] { return list }
        if let v = metrics[key] { return [v] }
        return []
    }

    public static func encoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        e.dateEncodingStrategy = .iso8601
        e.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return e
    }

    public static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        d.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return d
    }
}

/// P50/P95 of pooled values (exact, by sorting — sessions are few).
public enum DevStats {
    public static func percentile(_ values: [Double], _ p: Double) -> Double? {
        values.isEmpty ? nil : percentile(sorted: values.sorted(), p)
    }

    private static func percentile(sorted: [Double], _ p: Double) -> Double {
        sorted[max(0, min(sorted.count - 1, Int((p / 100 * Double(sorted.count)).rounded(.up)) - 1))]
    }

    public struct Row: Sendable, Identifiable {
        public var id: String { key }
        public var key: String
        public var count: Int
        public var p50: Double
        public var p95: Double
        public var max: Double
    }

    /// One row per key across `records`, sorted by key.
    public static func summary(_ records: [DevSessionRecord]) -> [Row] {
        var pooled: [String: [Double]] = [:]
        for r in records {
            for (k, v) in r.metrics where v.isFinite { pooled[k, default: []].append(v) }
            for (k, list) in r.samples { pooled[k, default: []].append(contentsOf: list.filter(\.isFinite)) }
        }
        return pooled.sorted { $0.key < $1.key }.compactMap { key, values in
            let sorted = values.sorted()
            guard let max = sorted.last else { return nil }
            return Row(key: key, count: sorted.count, p50: percentile(sorted: sorted, 50),
                       p95: percentile(sorted: sorted, 95), max: max)
        }
    }
}
