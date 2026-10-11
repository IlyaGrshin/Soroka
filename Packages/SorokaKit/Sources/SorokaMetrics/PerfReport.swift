import Foundation

/// Environment labels attached to every perf/bench result so runs are comparable over time.
public struct RunEnvironment: Sendable, Codable, Equatable {
    public var appVersion: String
    public var gitSHA: String
    public var osBuild: String
    public var chip: String
    public var powerSource: String
    public var thermalState: String

    public static func current(appVersion: String = "dev", gitSHA: String = "unknown") -> Self {
        let info = ProcessInfo.processInfo
        return Self(
            appVersion: appVersion,
            gitSHA: gitSHA,
            osBuild: info.operatingSystemVersionString,
            chip: sysctlString("machdep.cpu.brand_string") ?? "unknown",
            powerSource: info.isLowPowerModeEnabled ? "low_power" : "normal",
            thermalState: String(describing: info.thermalState)
        )
    }

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(decoding: buffer.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
    }
}

/// JSON written by `soroka-bench` perf suites and consumed by `Bench/scripts/perf_gate.py`.
public struct PerfReport: Sendable, Codable {
    public var suite: String
    public var date: Date
    public var environment: RunEnvironment
    public var labels: [String: String]
    public var metrics: [String: LatencyHistogram.Summary]
    /// `PerfBudgets` by metric key: the gate reads them from the report instead of keeping its own copy.
    public var budgets: [String: Budget]

    public init(suite: String, environment: RunEnvironment, labels: [String: String] = [:],
                metrics: [String: LatencyHistogram.Summary]) {
        self.suite = suite
        self.date = Date()
        self.environment = environment
        self.labels = labels
        self.metrics = metrics
        budgets = Dictionary(uniqueKeysWithValues: PerfBudgets.all.map { ($0.key.rawValue, $0.value) })
    }

    public func write(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try encoder.encode(self).write(to: url)
    }
}
