import Darwin
import Foundation

/// One downloadable pack as declared in `Resources/packs.json`: what goes in (paths relative to the models directory,
/// globs allowed in the last component), which languages it serves and whether it is always installed.
public struct PackSpec: Sendable, Codable, Hashable, Identifiable {
    public var id: String
    public var title: String
    public var detail: String
    /// Language codes served by the pack ("ru", "en"); empty = language-independent.
    public var languages: [String]
    /// Installed with any selection (VAD, end of turn, speakers).
    public var required: Bool
    public var minAppVersion: String
    /// Shown before the signed manifest is loaded (offline, first launch).
    public var approxBytes: Int64
    public var files: [String]
    /// File-name globs removed from the matches of `files`.
    public var exclude: [String]?

    public init(id: String, title: String, detail: String = "", languages: [String] = [], required: Bool = false,
                minAppVersion: String = "0.0.0", approxBytes: Int64 = 0, files: [String], exclude: [String]? = nil) {
        self.id = id
        self.title = title
        self.detail = detail
        self.languages = languages
        self.required = required
        self.minAppVersion = minAppVersion
        self.approxBytes = approxBytes
        self.files = files
        self.exclude = exclude
    }
}

/// `packs.json`: the pack list shared by the app (titles, languages, where files go) and `soroka-pack` (what to
/// archive). Final file names live only here, so a re-converted model changes data, not code.
public struct PackCatalog: Sendable, Codable, Hashable {
    public var schema: Int
    public var packs: [PackSpec]

    public init(schema: Int = 1, packs: [PackSpec]) {
        self.schema = schema
        self.packs = packs
    }

    public init(data: Data) throws {
        self = try JSONDecoder().decode(PackCatalog.self, from: data)
    }

    /// The catalog shipped in this package.
    public static func bundled() throws -> PackCatalog {
        guard let url = Bundle.module.url(forResource: "packs", withExtension: "json") else {
            throw DeliveryError.invalidData("packs.json")
        }
        return try PackCatalog(data: Data(contentsOf: url))
    }

    public func pack(_ id: String) -> PackSpec? { packs.first { $0.id == id } }

    /// Required packs plus every pack serving one of `languages`.
    public func packIDs(for languages: Set<String>) -> Set<String> {
        Set(packs.filter { $0.required || !languages.isDisjoint(with: $0.languages) }.map(\.id))
    }

    /// The selectable languages, in catalog order.
    public var languages: [String] {
        var seen = Set<String>()
        return packs.flatMap(\.languages).filter { seen.insert($0).inserted }
    }
}

// MARK: - File resolution (packaging side)

extension PackSpec {
    /// Expands `files` under `root` (symlinks followed): sorted, unique relative paths. A literal path must exist and
    /// a glob must match at least one entry, otherwise the pack would ship incomplete.
    public func resolveFiles(in root: URL) throws -> [String] {
        var out: [String] = []
        for pattern in files {
            let components = pattern.split(separator: "/").map(String.init)
            guard let last = components.last, !components.contains(".."), !pattern.hasPrefix("/") else {
                throw DeliveryError.invalidData("путь \(pattern)")
            }
            let parent = components.dropLast().joined(separator: "/")
            if !Self.isGlob(last) {
                guard FileManager.default.fileExists(atPath: root.appending(path: pattern).path) else {
                    throw DeliveryError.missingFile(pattern)
                }
                out.append(pattern)
                continue
            }
            let directory = parent.isEmpty ? root : root.appending(path: parent)
            let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.resolvingSymlinksInPath().path)) ?? []
            let matched = names.sorted().filter { name in
                Self.matches(last, name) && !(exclude ?? []).contains { Self.matches($0, name) }
            }
            guard !matched.isEmpty else { throw DeliveryError.missingFile(pattern) }
            out += matched.map { parent.isEmpty ? $0 : "\(parent)/\($0)" }
        }
        var seen = Set<String>()
        return out.filter { seen.insert($0).inserted }
    }

    static func isGlob(_ s: String) -> Bool { s.contains { "*?[".contains($0) } }

    static func matches(_ pattern: String, _ name: String) -> Bool { fnmatch(pattern, name, 0) == 0 }
}
