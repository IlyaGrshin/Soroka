import Foundation

/// `models/installed-packs.json`: packs installed by the downloader (development symlinks are not listed here).
public struct InstalledPacks: Sendable, Codable, Hashable {
    /// Records written by apps before 0.2.5 may also name an AOT add-on (`addOn`, `addOnVersion`); it is ignored.
    public struct Entry: Sendable, Codable, Hashable {
        public var id: String
        public var version: String
        public var installedBytes: Int64
        public var files: [String]
        public var installedAt: Date

        public init(id: String, version: String, installedBytes: Int64, files: [String], installedAt: Date = Date()) {
            self.id = id
            self.version = version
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
            /// Installed, but the manifest has another version (also: a pack an older app installed for Core AI,
            /// `RuntimeMigration`).
            case update
        }

        /// The pack as this app installs it (`PackManifest.Pack.installable`).
        public var pack: PackManifest.Pack
        public var kind: Kind

        public init(pack: PackManifest.Pack, kind: Kind) {
            self.pack = pack
            self.kind = kind
        }

        public var id: String { pack.id }

        public var downloadBytes: Int64 { pack.archive.size }
        public var installedBytes: Int64 { pack.installedBytes }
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

    /// Packs as this app installs them (`PackManifest.Pack.installable`, the `coreml` variant). A variant has its own
    /// version, so a pack an older app installed for Core AI is planned as an update. A pack without the variant is
    /// left alone (not planned, not removed).
    /// - Parameter wanted: pack ids to have installed (required packs are added).
    public static func compute(manifest: PackManifest, wanted: Set<String>, installed: InstalledPacks,
                               appVersion: String) -> Self {
        let all = wanted.union(manifest.packs.filter(\.required).map(\.id))
        var plan = Self()
        for pack in manifest.packs.compactMap(\.installable) where all.contains(pack.id) {
            guard AppVersion.isAtLeast(appVersion, pack.minAppVersion) else {
                plan.blocked[pack.id] = pack.minAppVersion
                continue
            }
            if let current = installed.packs[pack.id] {
                if current.version != pack.version { plan.steps.append(Step(pack: pack, kind: .update)) }
            } else {
                plan.steps.append(Step(pack: pack, kind: .install))
            }
        }
        plan.removals = installed.packs.keys.filter { !all.contains($0) }.sorted()
        return plan
    }
}
