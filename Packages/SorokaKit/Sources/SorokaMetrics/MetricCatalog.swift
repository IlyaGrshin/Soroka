import Foundation

/// What a `PerfRecorder` value means, so the diagnostics screen and exports never show a count or a flag in «мс».
public enum MetricUnit: String, Sendable, Codable, CaseIterable {
    /// A duration in milliseconds (`*_ms`).
    case milliseconds = "ms"
    /// A duration in seconds (`*_s`).
    case seconds = "s"
    /// A number per event, e.g. live chunks per dictation (P50/P95 are counts).
    case count
    /// A factor, e.g. recognition speed «38×» (`asr.rtfx`).
    case ratio
    /// A 0/1 outcome per event: shown as «k из n» / percent (speculative tail hit, Smart Turn commit).
    case share
    /// An occurrence recorded as 1 each time (AOT load, CPU bridge): only how many times matters.
    case events
}

/// A `PerfRecorder` key split into the metric and the engine variant it was measured on:
/// `asr.decode_ms[gigaam_v3_e2e_rnnt@coreml:fp16_ane]` → base `asr.decode_ms`, variant `gigaam_v3_e2e_rnnt@coreml:fp16_ane`.
public struct MetricKey: Sendable, Hashable, Comparable {
    public let raw: String
    public let base: String
    public let variant: String?

    public init(_ raw: String) {
        self.raw = raw
        if raw.hasSuffix("]"), let open = raw.firstIndex(of: "[") {
            base = String(raw[..<open])
            let inner = raw[raw.index(after: open)..<raw.index(before: raw.endIndex)]
            variant = inner.isEmpty ? nil : String(inner)
        } else {
            base = raw
            variant = nil
        }
    }

    public var unit: MetricUnit {
        if let unit = Self.explicitUnits[base] { return unit }
        if base.hasPrefix("error.") { return .events } // `PerfRecorder.recordError`
        if base.hasSuffix("_ms") { return .milliseconds }
        if base.hasSuffix("_s") { return .seconds }
        return .count
    }

    /// Keys whose suffix does not tell the unit (flags, events, factors).
    static let explicitUnits: [String: MetricUnit] = [
        "asr.rtfx": .ratio,
        "diarization.ms_per_audio_s": .count,
        "dictation.speculative_hit": .share,
        "dictation.turn_commit": .share,
        "dictation.live_divergence_corrected": .share,
        "dictation.live_corrected": .share,
        "dictation.live_identical": .share,
        "dictation.first_word_ok": .share,
        "dictation.readback_corrected": .share,
        "dictation.vocab_learned": .events,
        "mic.non_silent": .share,
        "mic.idle_device_running": .share,
        "model.cpu_bridge": .events,
        "model.ane_bridge_failed": .events,
        "model.prewarm_failed": .events,
        "lid.cascade_short": .events,
        "live.lid_switches": .events,
        "insert.accessibility": .events,
        "insert.pasteboard": .events,
        "insert.failed": .events,
        "mic.device_change": .events,
        "mic.device_change_failed": .events,
        // Recorded as 1 per occurrence (they used to reach reports as latency rows).
        "mic.silent_restart": .events,
        "mic.no_input": .events,
        // The same by the kind of microphone (`MicHAL.kind`), and rebuilds for a stream that changed rate.
        "mic.no_input_builtin": .events,
        "mic.no_input_bluetooth": .events,
        "mic.no_input_wired": .events,
        "mic.no_input_virtual": .events,
        "mic.no_input_other": .events,
        "mic.format_rebuild": .events,
        "mic.zeros": .events,
        "mic.zeros_muted": .events,
        "mic.zeros_volume_zero": .events,
        "mic.zeros_lid_closed": .events,
        "mic.zeros_no_permission": .events,
        "mic.zeros_unknown": .events,
        "model.ane_recompiled": .events,
        "dictation.hands_free": .events,
        "dictation.voice_command": .events,
        "dictation.snippet": .events,
        // Settings in effect, once per report (`TelemetryEnvironment.settings`, 0/1).
        "dictation.auto_punctuation": .share,
        "dictation.auto_capitals": .share,
        "dictation.voice_commands_on": .share,
        "mic.chosen_manually": .share,
        "calls.post_s_per_audio_h": .seconds,
    ]

    /// Base key first, then variant (a stable order for the screen and exports).
    public static func < (a: Self, b: Self) -> Bool {
        (a.base, a.variant ?? "") < (b.base, b.variant ?? "")
    }
}

extension LatencyHistogram.Summary {
    /// Events with value 1 of a `.share` metric (values are 0/1, so the sum is mean × count).
    public var hits: Int { Int((mean * Double(count)).rounded()) }
}

/// The per-launch `PerfRecorder` snapshot as a shareable file: labels, units, n, P50/P95/max, the app and OS build,
/// power and thermal state. Metrics only (never text or audio).
public struct PerfSnapshotExport: Codable, Sendable, Equatable {
    public struct Entry: Codable, Sendable, Equatable {
        public var key: String
        public var metric: String
        public var variant: String?
        public var label: String
        public var unit: MetricUnit
        public var n: Int
        public var p50: Double
        public var p95: Double
        public var max: Double
        public var mean: Double
        /// `.share` metrics: events with value 1 (`hits` of `n`).
        public var hits: Int?
    }

    public struct Environment: Codable, Sendable, Equatable {
        public var appVersion: String
        public var appBuild: String
        public var macOS: String
        public var power: String
        public var thermal: String
        public var launchedAt: Date
        public var capturedAt: Date

        public init(appVersion: String, appBuild: String, macOS: String, power: String, thermal: String,
                    launchedAt: Date, capturedAt: Date) {
            self.appVersion = appVersion
            self.appBuild = appBuild
            self.macOS = macOS
            self.power = power
            self.thermal = thermal
            self.launchedAt = launchedAt
            self.capturedAt = capturedAt
        }

        /// This process: bundle version, macOS version + build, power source, thermal state.
        public static func current(launchedAt: Date, now: Date = Date()) -> Self {
            let info = Bundle.main.infoDictionary
            return Self(appVersion: info?["CFBundleShortVersionString"] as? String ?? "dev",
                        appBuild: info?["CFBundleVersion"] as? String ?? "—",
                        macOS: ProcessInfo.processInfo.operatingSystemVersionString,
                        power: ProcessSampler.powerSource(), thermal: ProcessInfo.processInfo.thermalState.name,
                        launchedAt: launchedAt, capturedAt: now)
        }
    }

    public var environment: Environment
    public var metrics: [Entry]

    public init(metrics: [String: LatencyHistogram.Summary], environment: Environment, label: (MetricKey) -> String) {
        self.environment = environment
        self.metrics = metrics.keys.map(MetricKey.init).sorted().compactMap { key in
            guard let s = metrics[key.raw] else { return nil }
            return Entry(key: key.raw, metric: key.base, variant: key.variant, label: label(key), unit: key.unit,
                         n: s.count, p50: s.p50, p95: s.p95, max: s.max, mean: s.mean,
                         hits: key.unit == .share ? s.hits : nil)
        }
    }

    public func json() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(self)
    }

    public static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(Self.self, from: data)
    }

    /// A Markdown table (for METRICS.md or a bug report): label, unit, n, P50, P95, max, the raw key.
    public func markdown() -> String {
        let env = environment
        var lines = [
            "Soroka \(env.appVersion) (\(env.appBuild)), macOS \(env.macOS), power \(env.power), thermal \(env.thermal), "
                + "\(env.capturedAt.formatted(.iso8601))",
            "",
            "| Metric | Engine | Unit | n | P50 | P95 | max | Key |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in metrics {
            let values: [String]
            switch e.unit {
            case .share:
                let percent = e.n == 0 ? 0 : Double(e.hits ?? 0) / Double(e.n) * 100
                values = ["\(e.hits ?? 0) / \(e.n) (\(Self.number(percent, 0)) %)", "", ""]
            case .events: values = ["", "", ""]
            default: values = [e.p50, e.p95, e.max].map { Self.number($0, e.unit == .count ? 0 : 1) }
            }
            let row = [e.label, e.variant ?? "", e.unit.rawValue, String(e.n)] + values + ["`\(e.key)`"]
            lines.append("| " + row.map { $0.replacingOccurrences(of: "|", with: "\\|") }.joined(separator: " | ") + " |")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// Locale-independent number with `digits` decimals ("12.5").
    static func number(_ value: Double, _ digits: Int) -> String {
        value.formatted(.number.precision(.fractionLength(digits)).locale(Locale(identifier: "en_US_POSIX")).grouping(.never))
    }
}
