import Darwin
import Foundation

/// One downloadable pack as declared in `Resources/packs.json`: what goes in (paths relative to the models directory,
/// globs allowed in the last component), which languages it serves and whether it is always installed.
public struct PackSpec: Sendable, Codable, Hashable, Identifiable {
    public var id: String
    /// Russian (the source language); also the fallback when `titles` has no entry for the UI language.
    public var title: String
    public var detail: String
    /// Translations by language code ("en"). Optional, so catalogs and manifests without them still decode.
    public var titles: [String: String]?
    public var details: [String: String]?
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
    /// The pack's files for another model runtime ("coreml": the `.mlmodelc` assets of macOS 26), packed by
    /// `soroka-pack build` as a variant of the same pack (`PackManifest.Pack.runtimes`: own version, files, archive)
    /// that only that runtime installs.
    public var runtimes: [String: RuntimeFiles]?

    public struct RuntimeFiles: Sendable, Codable, Hashable {
        public var files: [String]
        public var exclude: [String]?
        public var approxBytes: Int64?
        /// Oldest app that can run this variant's models (nil = the pack's `minAppVersion`).
        public var minAppVersion: String?

        public init(files: [String], exclude: [String]? = nil, approxBytes: Int64? = nil, minAppVersion: String? = nil) {
            self.files = files
            self.exclude = exclude
            self.approxBytes = approxBytes
            self.minAppVersion = minAppVersion
        }
    }

    public init(id: String, title: String, detail: String = "", titles: [String: String]? = nil,
                details: [String: String]? = nil, languages: [String] = [], required: Bool = false,
                minAppVersion: String = "0.0.0", approxBytes: Int64 = 0, files: [String], exclude: [String]? = nil) {
        self.id = id
        self.title = title
        self.detail = detail
        self.titles = titles
        self.details = details
        self.languages = languages
        self.required = required
        self.minAppVersion = minAppVersion
        self.approxBytes = approxBytes
        self.files = files
        self.exclude = exclude
    }
}

extension PackSpec {
    /// The pack as `runtime` installs it: the variant's files, size estimate and minimum app version, or the pack
    /// unchanged when it has no variant for that runtime (nil = the base runtime, Core AI). The result has no variants.
    public func forRuntime(_ runtime: String?) -> PackSpec {
        var spec = self
        spec.runtimes = nil
        guard let runtime, let variant = runtimes?[runtime] else { return spec }
        spec.files = variant.files
        spec.exclude = variant.exclude
        spec.approxBytes = variant.approxBytes ?? approxBytes
        spec.minAppVersion = variant.minAppVersion ?? minAppVersion
        return spec
    }

    /// Title in the UI language (`Bundle.main.preferredLocalizations`), else the Russian `title`.
    public func localizedTitle(languages: [String] = Bundle.main.preferredLocalizations) -> String {
        LocalizedText.pick(titles, fallback: title, languages: languages)
    }

    public func localizedDetail(languages: [String] = Bundle.main.preferredLocalizations) -> String {
        LocalizedText.pick(details, fallback: detail, languages: languages)
    }
}

/// Picks a translation from a `{"ru": …, "en": …}` map for the first matching language ("en-GB" matches "en").
public enum LocalizedText {
    public static func pick(_ values: [String: String]?, fallback: String, languages: [String]) -> String {
        guard let values, !values.isEmpty else { return fallback }
        for language in languages {
            let base = String(language.prefix { $0 != "-" && $0 != "_" })
            if let text = values[language] ?? values[base], !text.isEmpty { return text }
        }
        return fallback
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
        self = try JSONDecoder().decode(Self.self, from: data)
    }

    /// The catalog shipped in this package.
    public static func bundled() throws -> Self {
        guard let url = Bundle.module.url(forResource: "packs", withExtension: "json") else {
            throw DeliveryError.invalidData("packs.json")
        }
        return try Self(data: Data(contentsOf: url))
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
                throw DeliveryError.invalidData(String(localized: "путь \(pattern)", bundle: .module, comment: "Invalid file path in a pack"))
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
