import Foundation

// Privacy contract (plan.md «Технические метрики от пользователей», Settings → О программе → «Что отправляется»).
//
// Sent only after the user agreed (off until then), at most once a day, to the model host (`SorokaModelsURL`,
// POST /t/v1, HMAC like the model downloads). NEVER sent: text (recognized, inserted, typed, vocabulary), audio,
// keystrokes, window / document / app names or bundle IDs, exact event timestamps, user or host names, serial numbers,
// hardware UUIDs, IP-derived data or any persistent identifier (there is no install ID: every report stands alone).
//
// Sent: the Mac model identifier, chip name, RAM rounded to a standard size, macOS version + build, Soroka version +
// build + channel, installed packs and their versions, the UI language; per metric n + P50 + P95 + max over the
// reporting period (rounded to 3 significant digits); 0/1 shares as n + hits; event counts; which compute unit each
// model asset ended up on and its on-device preparation time; usage totals in coarse buckets; error codes (type and
// case only). Every string is either a fixed enum value or validated against a strict pattern
// (`TelemetryPayload.validated()`), and the Worker rejects anything else (Tools/cloudflare/nest-worker).

/// One report: the aggregate of one reporting period (≈ a day, at most 7). Schema version `schema` = 1.
/// JSON keys are spelled out (snake_case) because the Worker validates them one by one: adding a field means a new
/// schema version on both sides.
public struct TelemetryPayload: Codable, Sendable, Equatable {
    public static let schemaVersion = 1
    /// The Worker refuses larger bodies; `validated()` drops the latency entries with the fewest samples to fit.
    public static let maxBytes = 16 * 1024

    public var schema: Int
    /// Whole days the period covered (1…7): the aggregate's age, not a date.
    public var periodDays: Int
    public var machine: Machine
    public var app: App
    public var packs: [Pack]
    /// Metric key (`dictation.e2e_ms`, `asr.encoder_ms[gigaam_v3_e2e_rnnt@coreai:fp16_ane]`) → distribution.
    public var latency: [String: Latency]
    /// 0/1 outcome metrics (`dictation.speculative_hit`): how many of n were 1.
    public var shares: [String: Share]
    /// Event counts (`insert.accessibility`, `insert.pasteboard`, `insert.failed`, `mic.device_change`, `model.cpu_bridge`…).
    public var counts: [String: Int]
    public var usage: Usage
    public var placement: [Placement]
    /// `<area>.<code>` (`dictation.SorokaError.audio`, `delivery.NSURLErrorDomain.-1009`) → count.
    public var errors: [String: Int]

    enum CodingKeys: String, CodingKey {
        case schema, machine, app, packs, latency, shares, counts, usage, placement, errors
        case periodDays = "period_days"
    }

    public struct Machine: Codable, Sendable, Equatable {
        /// `hw.model`, e.g. "Mac16,10".
        public var model: String
        /// e.g. "Apple M4 Pro".
        public var chip: String
        /// Rounded to a standard configuration (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512).
        public var ramGB: Int
        /// e.g. "27.0.1".
        public var macOS: String
        /// e.g. "26A5288d".
        public var macOSBuild: String
        /// "ru", "en" or "other".
        public var uiLanguage: String

        enum CodingKeys: String, CodingKey {
            case model, chip
            case ramGB = "ram_gb"
            case macOS = "macos"
            case macOSBuild = "macos_build"
            case uiLanguage = "ui_language"
        }

        public init(model: String, chip: String, ramGB: Int, macOS: String, macOSBuild: String, uiLanguage: String) {
            self.model = model
            self.chip = chip
            self.ramGB = ramGB
            self.macOS = macOS
            self.macOSBuild = macOSBuild
            self.uiLanguage = uiLanguage
        }
    }

    public struct App: Codable, Sendable, Equatable {
        public var version: String
        public var build: String
        /// "release", "beta" or "dev".
        public var channel: String

        public init(version: String, build: String, channel: String) {
            self.version = version
            self.build = build
            self.channel = channel
        }
    }

    public struct Pack: Codable, Sendable, Equatable {
        /// "core", "ru", "en".
        public var id: String
        /// The pack's content hash (the same for everyone with that pack).
        public var version: String

        public init(id: String, version: String) {
            self.id = id
            self.version = version
        }
    }

    public struct Latency: Codable, Sendable, Equatable {
        public var n: Int
        public var p50: Double
        public var p95: Double
        public var max: Double
    }

    public struct Share: Codable, Sendable, Equatable {
        public var n: Int
        public var hits: Int
    }

    /// Totals as bucket lower bounds (`TelemetryBuckets`), never exact durations.
    public struct Usage: Codable, Sendable, Equatable {
        public var dictations: Int
        /// Total dictated audio, minutes, as a bucket: 0, 1, 5, 15, 30, 60, 120, 240.
        public var dictationMinutes: Int
        public var calls: Int
        /// Total recorded call time, minutes, as a bucket: 0, 15, 30, 60, 120, 240, 480, 960.
        public var callMinutes: Int

        enum CodingKeys: String, CodingKey {
            case dictations, calls
            case dictationMinutes = "dictation_minutes"
            case callMinutes = "call_minutes"
        }
    }

    /// Where one model asset ran: the compute unit asked for, how it was served and how long preparing it took.
    public struct Placement: Codable, Sendable, Equatable {
        /// Asset file name, e.g. "gigaam_v3_e2e_rnnt_pal6_v2_ane.aimodel".
        public var asset: String
        /// "neuralEngine", "cpu", "gpu" or "default".
        public var unit: String
        /// Last load: "aotCache", "aot", "cache" or "jit" (`ModelLoadSource`).
        public var source: String
        public var loads: Int
        /// A CPU bridge served while the Neural Engine model was being prepared.
        public var cpuBridge: Bool
        /// Longest on-device preparation (source "jit" / "aot"), ms; nil when every load came from a cache.
        public var prepareMs: Double?

        enum CodingKeys: String, CodingKey {
            case asset, unit, source, loads
            case cpuBridge = "cpu_bridge"
            case prepareMs = "prepare_ms"
        }
    }
}

// MARK: - Validation

/// The only string values a payload may carry: fixed vocabularies and strict patterns. Shared by `validated()` and the
/// tests; the Worker repeats the same rules.
public enum TelemetryRules {
    public static let channels: Set<String> = ["release", "beta", "dev"]
    public static let uiLanguages: Set<String> = ["ru", "en", "other"]
    public static let units: Set<String> = ["neuralEngine", "cpu", "gpu", "default"]
    public static let sources: Set<String> = ["aotCache", "aot", "cache", "jit"]
    public static let packIDs: Set<String> = ["core", "ru", "en"]
    public static let ramSizes = [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512]

    /// Metric families that may leave the Mac (all are timings, counts or 0/1 flags; bench-only families are not).
    public static let metricFamilies = ["dictation.", "asr.", "live.", "lid.", "mic.", "model.", "smart_turn.",
                                        "diarization.", "calls.", "insert.", "post.", "storage."]

    static var modelPattern: some RegexComponent { /^[A-Za-z]{2,16}[0-9]{1,3},[0-9]{1,3}$/ }
    static var chipPattern: some RegexComponent { /^Apple M[0-9]{1,2}( (Pro|Max|Ultra))?$/ }
    static var versionPattern: some RegexComponent { /^[0-9]{1,3}(\.[0-9]{1,3}){0,3}$/ }
    static var buildPattern: some RegexComponent { /^[0-9A-Za-z]{1,16}$/ }
    static var appVersionPattern: some RegexComponent { /^[0-9]{1,3}(\.[0-9]{1,3}){0,3}(-[a-z]{1,8}[0-9]{0,3})?$/ }
    static var packVersionPattern: some RegexComponent { /^[0-9A-Za-z._-]{1,64}$/ }
    static var assetPattern: some RegexComponent { /^[a-z0-9_.-]{1,96}$/ }
    /// `family.name` with an optional `[variant]` (an engine, e.g. `gigaam_v3_e2e_rnnt@coreai:fp16_ane`).
    static var metricPattern: some RegexComponent { /^[a-z0-9_]{1,24}\.[a-z0-9_]{1,48}(\[[A-Za-z0-9_.:@-]{1,80}\])?$/ }
    static var errorPattern: some RegexComponent { /^[a-z]{1,16}\.[A-Za-z0-9_.-]{1,80}$/ }

    public static func isMetricKey(_ key: String) -> Bool {
        key.wholeMatch(of: metricPattern) != nil && metricFamilies.contains { key.hasPrefix($0) }
    }

    public static func isErrorKey(_ key: String) -> Bool { key.wholeMatch(of: errorPattern) != nil }

    /// `hw.model` if it looks like one ("Mac16,10", "MacBookPro18,3"), else "unknown".
    public static func model(_ s: String) -> String { s.wholeMatch(of: modelPattern) != nil ? s : "unknown" }
    public static func chip(_ s: String) -> String { s.wholeMatch(of: chipPattern) != nil ? s : "unknown" }
    public static func version(_ s: String) -> String { s.wholeMatch(of: versionPattern) != nil ? s : "unknown" }
    public static func build(_ s: String) -> String { s.wholeMatch(of: buildPattern) != nil ? s : "unknown" }
    public static func appVersion(_ s: String) -> String { s.wholeMatch(of: appVersionPattern) != nil ? s : "unknown" }
    public static func asset(_ s: String) -> String? { s.wholeMatch(of: assetPattern) != nil ? s : nil }

    /// The nearest standard RAM size.
    public static func ramGB(bytes: UInt64) -> Int {
        let gb = Double(bytes) / 1_073_741_824
        return ramSizes.min { abs(Double($0) - gb) < abs(Double($1) - gb) } ?? 8
    }

    /// 3 significant digits: 1234.5 → 1230, 12.345 → 12.3, 0.01234 → 0.0123.
    public static func round3(_ v: Double) -> Double {
        guard v.isFinite, v != 0 else { return 0 }
        let scale = pow(10, 2 - floor(log10(abs(v))))
        return (v * scale).rounded() / scale
    }

    /// The largest `bounds` value ≤ `value` (bucket lower bound).
    public static func bucket(_ value: Double, _ bounds: [Int]) -> Int {
        bounds.last { Double($0) <= value } ?? 0
    }

    /// Entries per section (the Worker's `LIMITS`: one Analytics Engine row each, ≤ 250 rows per request).
    public static let maxLatency = 140, maxShares = 30, maxCounts = 40, maxErrors = 20, maxPlacements = 16

    /// The `limit` entries with the most samples.
    static func top<V>(_ dict: [String: V], _ limit: Int, by weight: (V) -> Int) -> [String: V] {
        guard dict.count > limit else { return dict }
        let kept = dict.sorted { (weight($0.value), $1.key) > (weight($1.value), $0.key) }.prefix(limit)
        return Dictionary(uniqueKeysWithValues: kept.map { ($0.key, $0.value) })
    }

    public static let dictationMinuteBuckets = [0, 1, 5, 15, 30, 60, 120, 240]
    public static let callMinuteBuckets = [0, 15, 30, 60, 120, 240, 480, 960]
}

extension TelemetryPayload {
    /// The payload with every string checked against `TelemetryRules` (anything else is replaced by "unknown" or
    /// dropped) and trimmed to `maxBytes`.
    public func validated() -> TelemetryPayload {
        var p = self
        p.schema = Self.schemaVersion
        p.periodDays = min(max(periodDays, 1), 7)
        p.machine.model = TelemetryRules.model(machine.model)
        p.machine.chip = TelemetryRules.chip(machine.chip)
        p.machine.ramGB = TelemetryRules.ramSizes.contains(machine.ramGB) ? machine.ramGB : 0
        p.machine.macOS = TelemetryRules.version(machine.macOS)
        p.machine.macOSBuild = TelemetryRules.build(machine.macOSBuild)
        if !TelemetryRules.uiLanguages.contains(machine.uiLanguage) { p.machine.uiLanguage = "other" }
        p.app.version = TelemetryRules.appVersion(app.version)
        p.app.build = TelemetryRules.build(app.build)
        if !TelemetryRules.channels.contains(app.channel) { p.app.channel = "dev" }
        p.packs = packs.filter {
            TelemetryRules.packIDs.contains($0.id) && $0.version.wholeMatch(of: TelemetryRules.packVersionPattern) != nil
        }
        p.latency = TelemetryRules.top(latency.filter { TelemetryRules.isMetricKey($0.key) && $0.value.n > 0 },
                                       TelemetryRules.maxLatency, by: \.n)
        p.shares = TelemetryRules.top(shares.filter { TelemetryRules.isMetricKey($0.key) && $0.value.n > 0 && $0.value.hits <= $0.value.n },
                                      TelemetryRules.maxShares, by: \.n)
        p.counts = TelemetryRules.top(counts.filter { TelemetryRules.isMetricKey($0.key) && $0.value > 0 },
                                      TelemetryRules.maxCounts) { $0 }
        p.errors = TelemetryRules.top(errors.filter { TelemetryRules.isErrorKey($0.key) && $0.value > 0 },
                                      TelemetryRules.maxErrors) { $0 }
        p.placement = placement.compactMap { item in
            guard let asset = TelemetryRules.asset(item.asset), TelemetryRules.units.contains(item.unit),
                  TelemetryRules.sources.contains(item.source) else { return nil }
            var item = item
            item.asset = asset
            return item
        }
        p.placement = Array(p.placement.sorted { $0.loads > $1.loads }.prefix(TelemetryRules.maxPlacements))
        p.packs = Array(p.packs.prefix(TelemetryRules.packIDs.count))
        // Size cap: drop the least informative latency entries (fewest samples) first, ~80 bytes per entry at a time.
        var size = (try? p.json().count) ?? 0
        while size > Self.maxBytes, !p.latency.isEmpty {
            let excess = max(1, (size - Self.maxBytes) / 80)
            for (key, _) in p.latency.sorted(by: { ($0.value.n, $0.key) < ($1.value.n, $1.key) }).prefix(excess) {
                p.latency[key] = nil
            }
            size = (try? p.json().count) ?? 0
        }
        return p
    }

    /// Compact JSON with sorted keys (what goes over the wire).
    public func json() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(self)
    }

    /// The same JSON, indented (Settings → «Что отправляется»).
    public func prettyJSON() -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return (try? encoder.encode(self)).map { String(decoding: $0, as: UTF8.self) } ?? "{}"
    }
}
