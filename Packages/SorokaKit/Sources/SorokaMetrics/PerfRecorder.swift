import Foundation
import os
import Synchronization
import SorokaCore

/// Process-wide aggregator of latency metrics. Thread-safe; recording takes a short lock and allocates only the
/// first time a metric is seen in a launch (and, for the telemetry period, the first time after each `drainPeriod`).
///
/// Two views of the same values: everything since launch (Settings → Диагностика, exports) and the current telemetry
/// period, which `SorokaTelemetry` drains every few minutes into its daily aggregate (only with the user's consent).
public final class PerfRecorder: Sendable {
    public static let shared = PerfRecorder()

    private struct State {
        var launch: [String: LatencyHistogram] = [:]
        var period: [String: LatencyHistogram] = [:]
    }

    private let state = Mutex(State())

    public init() {}

    public func record(_ metric: Metric, _ value: Double) {
        record(metric.rawValue, value)
    }

    /// Records under an arbitrary key, e.g. `"asr.segment_ms[gigaam_v3_e2e_ctc_int8]"`.
    public func record(_ key: String, _ value: Double) {
        state.withLock {
            $0.launch[key, default: LatencyHistogram()].record(value)
            $0.period[key, default: LatencyHistogram()].record(value)
        }
    }

    /// Counts one failure under `error.<area>[<code>]`: the error's type and case (or NSError domain and code), never
    /// its message (`ErrorCode`). `area` is a fixed word: "dictation", "engine", "calls", "captions", "delivery".
    public func recordError(_ error: any Error, area: StaticString) {
        record("error.\(area)[\(ErrorCode.of(error))]", 1)
    }

    /// Values recorded since the previous drain (or launch); the period starts over. O(1) under the lock: the next
    /// record of each key allocates its histogram again.
    public func drainPeriod() -> [String: LatencyHistogram] {
        state.withLock { state in
            defer { state.period = [:] }
            return state.period
        }
    }

    public func record(_ trace: TraceContext) {
        for (metric, ms) in trace.intervals { record(metric, ms) }
    }

    public func snapshot() -> [String: LatencyHistogram.Summary] {
        state.withLock { $0.launch.mapValues(\.summary) }
    }

    public func histograms() -> [String: LatencyHistogram] {
        state.withLock { $0.launch }
    }

    /// Clears both views (bench suites between runs).
    public func reset() {
        state.withLock {
            $0.launch.removeAll(keepingCapacity: true)
            $0.period.removeAll(keepingCapacity: true)
        }
    }
}

/// Signpost intervals with stable names, visible in Instruments next to the Core AI instrument.
public enum Signposts {
    public static let dictation = OSSignposter(subsystem: "com.grshn.soroka", category: "Dictation")
    public static let live = OSSignposter(subsystem: "com.grshn.soroka", category: "Live")
    public static let model = OSSignposter(subsystem: "com.grshn.soroka", category: "Model")

    /// Runs `body` inside a signpost interval and records its duration under `key`.
    @discardableResult
    public static func measure<T>(
        _ signposter: OSSignposter, _ name: StaticString, key: String? = nil,
        _ body: () async throws -> T
    ) async rethrows -> T {
        let state = signposter.beginInterval(name)
        let start = Timestamp.now()
        defer {
            signposter.endInterval(name, state)
            if let key { PerfRecorder.shared.record(key, start.milliseconds(to: .now())) }
        }
        return try await body()
    }
}
