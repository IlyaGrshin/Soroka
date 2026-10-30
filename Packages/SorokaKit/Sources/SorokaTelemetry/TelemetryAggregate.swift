import Foundation
import SorokaMetrics

/// One reporting period's numbers, kept on disk between launches until sent: merged latency histograms (only keys
/// that may leave the Mac) and model placements. No text, no names, no timestamps besides the period start, which
/// stays local (the report carries whole days only).
public struct TelemetryAggregate: Codable, Sendable, Equatable {
    /// When the first value of this period was recorded (local only).
    public var periodStart: Date?
    public var histograms: [String: LatencyHistogram.Sparse] = [:]
    /// `asset|unit` → placement.
    public var placements: [String: PlacementRecord] = [:]

    public struct PlacementRecord: Codable, Sendable, Equatable {
        public var asset: String
        public var unit: String
        public var source: String
        public var loads: Int
        public var cpuBridge: Bool
        public var prepareMs: Double?
    }

    public init() {}

    public var isEmpty: Bool { histograms.isEmpty && placements.isEmpty }

    /// Adds a drained `PerfRecorder` period. Keys outside `TelemetryRules` (bench-only families, malformed keys) are
    /// never stored.
    public mutating func merge(_ drained: [String: LatencyHistogram], now: Date) {
        for (key, histogram) in drained where !histogram.isEmpty && Self.isCollected(key) {
            var merged = histograms[key].map(LatencyHistogram.init) ?? LatencyHistogram()
            merged.merge(histogram)
            histograms[key] = merged.sparse
            if periodStart == nil { periodStart = now }
        }
    }

    /// A finished model load (`ModelLoadEvents` `.ready`). `bridged`: a CPU bridge served first.
    public mutating func recordLoad(asset: String, unit: String, source: String, bridged: Bool, milliseconds: Double,
                                    now: Date) {
        guard let asset = TelemetryRules.asset(asset.lowercased()), TelemetryRules.units.contains(unit),
              TelemetryRules.sources.contains(source) else { return }
        let key = "\(asset)|\(unit)"
        var record = placements[key] ?? PlacementRecord(asset: asset, unit: unit, source: source, loads: 0,
                                                        cpuBridge: false, prepareMs: nil)
        record.loads += 1
        record.source = source
        record.cpuBridge = record.cpuBridge || bridged
        if source == "jit" || source == "aot" {
            record.prepareMs = max(record.prepareMs ?? 0, milliseconds)
        }
        placements[key] = record
        if periodStart == nil { periodStart = now }
    }

    static func isCollected(_ key: String) -> Bool {
        let base = MetricKey(key).base
        if base.hasPrefix("error.") { return errorKey(key) != nil }
        return TelemetryRules.isMetricKey(key)
    }

    /// `error.dictation[SorokaError.audio]` → `dictation.SorokaError.audio`.
    static func errorKey(_ key: String) -> String? {
        let parsed = MetricKey(key)
        guard let variant = parsed.variant else { return nil }
        let candidate = "\(parsed.base.dropFirst("error.".count)).\(variant)"
        return TelemetryRules.isErrorKey(candidate) ? candidate : nil
    }

    /// The report for this period (already `validated()`).
    public func payload(environment: TelemetryEnvironment, now: Date) -> TelemetryPayload {
        var latency: [String: TelemetryPayload.Latency] = [:]
        var shares: [String: TelemetryPayload.Share] = [:]
        var counts: [String: Int] = [:]
        var errors: [String: Int] = [:]
        var usage = TelemetryPayload.Usage(dictations: 0, dictationMinutes: 0, calls: 0, callMinutes: 0)
        for (key, sparse) in histograms {
            let histogram = LatencyHistogram(sparse)
            let metric = MetricKey(key)
            switch metric.base {
            case "dictation.audio_s":
                usage.dictations += histogram.count
                usage.dictationMinutes = TelemetryRules.bucket(histogram.sum / 60, TelemetryRules.dictationMinuteBuckets)
                continue
            case "calls.duration_s":
                usage.calls += histogram.count
                usage.callMinutes = TelemetryRules.bucket(histogram.sum / 60, TelemetryRules.callMinuteBuckets)
                continue
            default: break
            }
            if metric.base.hasPrefix("error.") {
                if let code = Self.errorKey(key) { errors[code, default: 0] += histogram.count }
                continue
            }
            switch metric.unit {
            case .events:
                counts[key] = histogram.count
            case .share:
                let s = histogram.summary
                shares[key] = .init(n: s.count, hits: s.hits)
            case .milliseconds, .seconds, .count, .ratio:
                let s = histogram.summary
                latency[key] = .init(n: s.count, p50: TelemetryRules.round3(s.p50), p95: TelemetryRules.round3(s.p95),
                                     max: TelemetryRules.round3(s.max))
            }
        }
        for (key, on) in environment.settings where TelemetryRules.isMetricKey(key) {
            shares[key] = .init(n: 1, hits: on ? 1 : 0)
        }
        let placement = placements.values.sorted { ($0.asset, $0.unit) < ($1.asset, $1.unit) }.map {
            TelemetryPayload.Placement(asset: $0.asset, unit: $0.unit, source: $0.source, loads: $0.loads,
                                       cpuBridge: $0.cpuBridge, prepareMs: $0.prepareMs.map(TelemetryRules.round3))
        }
        let days = periodStart.map { max(1, Int((now.timeIntervalSince($0) / 86_400).rounded(.up))) } ?? 1
        return TelemetryPayload(schema: TelemetryPayload.schemaVersion, periodDays: days, machine: environment.machine,
                                app: environment.app, packs: environment.packs, latency: latency, shares: shares,
                                counts: counts, usage: usage, placement: placement, errors: errors).validated()
    }
}
