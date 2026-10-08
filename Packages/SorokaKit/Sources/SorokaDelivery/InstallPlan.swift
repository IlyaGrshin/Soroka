import Foundation

/// `models/installed-packs.json`: packs installed by the downloader (development symlinks are not listed here).
public struct InstalledPacks: Sendable, Codable, Hashable {
    public struct Entry: Sendable, Codable, Hashable {
        public var id: String
        public var version: String
        /// Architecture of the installed AOT add-on, if any.
        public var addOn: String?
        public var addOnVersion: String?
        public var installedBytes: Int64
        public var files: [String]
        public var installedAt: Date

        public init(id: String, version: String, addOn: String? = nil, addOnVersion: String? = nil, installedBytes: Int64,
                    files: [String], installedAt: Date = Date()) {
            self.id = id
            self.version = version
            self.addOn = addOn
            self.addOnVersion = addOnVersion
            self.installedBytes = installedBytes
            self.files = files
            self.installedAt = installedAt
        }
    }

    public var packs: [String: Entry]

    public init(packs: [String: Entry] = [:]) { self.packs = packs }

    public static let fileName = "installed-packs.json"

    /// The record in `modelsDirectory`; empty when missing or unreadable.
    public static func load(from modelsDirectory: URL) -> Self {
        let url = modelsDirectory.appending(path: fileName)
        guard let data = try? Data(contentsOf: url) else { return Self() }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return (try? decoder.decode(Self.self, from: data)) ?? Self()
    }

    /// Atomic write (temporary file + rename).
    public func save(to modelsDirectory: URL) throws {
        try FileManager.default.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: modelsDirectory.appending(path: Self.fileName), options: .atomic)
    }
}

/// Where model files live: `models/<path>` (development symlinks from `Tools/install_dev_models.sh`, older manual
/// installs) wins over `models/<pack>/<path>` (downloaded packs).
public enum ModelLayout {
    public static func resolve(_ relative: String, root: URL, packIDs: [String]) -> URL? {
        let fm = FileManager.default
        let direct = root.appending(path: relative)
        if fm.fileExists(atPath: direct.path) { return direct }
        for id in packIDs {
            let url = root.appending(path: id).appending(path: relative)
            if fm.fileExists(atPath: url.path) { return url }
        }
        return nil
    }
}

/// What to download, update, add and remove to reach a language selection.
public struct InstallPlan: Sendable, Hashable {
    public struct Step: Sendable, Hashable, Identifiable {
        public enum Kind: String, Sendable, Hashable {
            /// Not installed yet.
            case install
            /// Installed, but the manifest has another version.
            case update
            /// Same version installed; only this Mac's AOT add-on is missing or outdated.
            case addOn
        }

        public var pack: PackManifest.Pack
        public var kind: Kind
        /// The add-on to install with it (this Mac's architecture), if the manifest has one.
        public var addOn: PackManifest.AddOn?

        public var id: String { pack.id }
        public var includesBase: Bool { kind != .addOn }

        public var downloadBytes: Int64 { (includesBase ? pack.archive.size : 0) + (addOn?.archive.size ?? 0) }
        public var installedBytes: Int64 { (includesBase ? pack.installedBytes : 0) + (addOn?.installedBytes ?? 0) }
    }

    public var steps: [Step]
    /// Installed pack ids no longer wanted.
    public var removals: [String]
    /// Wanted packs this app version can't use (pack id → minimum app version).
    public var blocked: [String: String]

    public var isEmpty: Bool { steps.isEmpty && removals.isEmpty }
    public var downloadBytes: Int64 { steps.map(\.downloadBytes).reduce(0, +) }

    /// Free space needed before starting: every extracted pack, plus the largest archive (each archive is deleted
    /// once extracted, an update's old copy right after the swap), plus a margin.
    public var requiredFreeBytes: Int64 {
        guard !steps.isEmpty else { return 0 }
        return steps.map(\.installedBytes).reduce(0, +) + (steps.map(\.downloadBytes).max() ?? 0) + 100_000_000
    }

    public init(steps: [Step] = [], removals: [String] = [], blocked: [String: String] = [:]) {
        self.steps = steps
        self.removals = removals
        self.blocked = blocked
    }

    /// - Parameters:
    ///   - wanted: pack ids to have installed (required packs are added).
    ///   - architecture: `AIModel.deviceArchitectureName`; nil = no add-ons.
    ///   - runtime: the model runtime's pack variant to install ("coreml"), nil = the base files (`Pack.resolved(for:)`).
    ///     A variant has its own version, so switching runtimes updates the pack.
    public static func compute(manifest: PackManifest, wanted: Set<String>, installed: InstalledPacks,
                               architecture: String?, appVersion: String, runtime: String? = nil) -> Self {
        let all = wanted.union(manifest.packs.filter(\.required).map(\.id))
        var plan = Self()
        for pack in manifest.packs.map({ $0.resolved(for: runtime) }) where all.contains(pack.id) {
            guard AppVersion.isAtLeast(appVersion, pack.minAppVersion) else {
                plan.blocked[pack.id] = pack.minAppVersion
                continue
            }
            let addOn = pack.addOn(for: architecture)
            if let current = installed.packs[pack.id] {
                if current.version != pack.version {
                    plan.steps.append(Step(pack: pack, kind: .update, addOn: addOn))
                } else if let addOn, current.addOn != addOn.architecture || current.addOnVersion != addOn.version {
                    plan.steps.append(Step(pack: pack, kind: .addOn, addOn: addOn))
                }
            } else {
                plan.steps.append(Step(pack: pack, kind: .install, addOn: addOn))
            }
        }
        plan.removals = installed.packs.keys.filter { !all.contains($0) }.sorted()
        return plan
    }
}
