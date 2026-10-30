import Foundation

/// The non-metric part of a report: this Mac's hardware class, the OS and app versions, installed packs.
/// Nothing here identifies a person or a machine: no serial number, hardware UUID, host or user name.
public struct TelemetryEnvironment: Sendable, Equatable {
    public var machine: TelemetryPayload.Machine
    public var app: TelemetryPayload.App
    public var packs: [TelemetryPayload.Pack]
    /// Settings in effect when the report is made, e.g. `dictation.auto_punctuation` → on: one 0/1 share each per
    /// report (not per dictation).
    public var settings: [String: Bool]

    public init(machine: TelemetryPayload.Machine, app: TelemetryPayload.App, packs: [TelemetryPayload.Pack],
                settings: [String: Bool] = [:]) {
        self.machine = machine
        self.app = app
        self.packs = packs
        self.settings = settings
    }

    /// This Mac and process. `packs`: installed pack id → version; `channel`: "release", "beta" or "dev".
    public static func current(appVersion: String, appBuild: String, channel: String, packs: [String: String],
                               uiLanguage: String, settings: [String: Bool] = [:]) -> Self {
        let os = ProcessInfo.processInfo.operatingSystemVersion
        let patch = os.patchVersion > 0 ? ".\(os.patchVersion)" : ""
        let machine = TelemetryPayload.Machine(
            model: sysctlString("hw.model") ?? "unknown",
            chip: sysctlString("machdep.cpu.brand_string") ?? "unknown",
            ramGB: TelemetryRules.ramGB(bytes: ProcessInfo.processInfo.physicalMemory),
            macOS: "\(os.majorVersion).\(os.minorVersion)\(patch)",
            macOSBuild: sysctlString("kern.osversion") ?? "unknown",
            uiLanguage: uiLanguage.hasPrefix("ru") ? "ru" : uiLanguage.hasPrefix("en") ? "en" : "other")
        return Self(machine: machine, app: .init(version: appVersion, build: appBuild, channel: channel),
                    packs: packs.sorted { $0.key < $1.key }.map { .init(id: $0.key, version: $0.value) }, settings: settings)
    }

    static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(decoding: buffer.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
    }
}
