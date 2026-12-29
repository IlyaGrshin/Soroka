import Foundation

public extension Language {
    /// The language of a system identifier («de-AT», «zh-HK», «sr-Latn-RS», «no»); nil when Soroka has none for it.
    init?(system identifier: String) {
        let language = Locale.Language(identifier: identifier)
        guard let code = language.languageCode?.identifier else { return nil }
        // The script written by default where the identifier names none (zh-HK → Hant).
        let script = Locale.Language(identifier: language.maximalIdentifier).script?.identifier
        switch (code, script) {
        case ("zh", "Hant"): self = .zhHant
        case ("zh", _): self = .zhHans
        case ("sr", "Latn"): self = .srLatn
        case ("uz", "Cyrl"): self = .uzCyrl
        case ("ku", "Arab"): self = .ckb
        case ("ku", _), ("kmr", _): self = .ku
        case ("no", _): self = .nb
        case ("iw", _): self = .he
        case ("in", _): self = .id
        default:
            guard let match = Self(rawValue: code) else { return nil }
            self = match
        }
    }
}

/// The dictation languages this Mac suggests: the system's language list, its keyboards and its region.
public struct LanguageSuggestions: Equatable, Sendable {
    /// Ticked for the user on the first run: the system language, and the other languages they set up a keyboard or a
    /// system language for. English only as the first system language, or when nothing else is supported: nearly every
    /// Mac has an English keyboard, and its model is the largest.
    public let preselected: [Language]
    /// Listed first: the preselected ones, English and the region's language.
    public let suggested: [Language]

    /// `preferred`: `Locale.preferredLanguages`; `keyboards`: the first language of each enabled keyboard;
    /// `region`: `Locale.current.region`.
    public init(preferred: [String], keyboards: [String], region: String?) {
        let system = preferred.compactMap(Language.init(system:))
        let first = system.first.map { [$0] } ?? []
        let others = (system + keyboards.compactMap(Language.init(system:))).filter { $0 != .en }
        let ticked = Self.unique(first + others)
        preselected = ticked.isEmpty ? [.en] : ticked
        suggested = Self.unique(preselected + [.en] + (region.map(Self.regional) ?? []))
    }

    /// The region's most used language, and its own one when that is a single other language (Kazakhstan: Russian and
    /// Kazakh). Regions with several (Russia, India) list only the first: search finds the rest.
    private static func regional(_ region: String) -> [Language] {
        let main = Language(system: Locale.Language(identifier: "und-\(region)").maximalIdentifier)
        let own = Language.allCases.filter {
            $0 != main && Locale.Language(identifier: Locale.Language(identifier: $0.rawValue).maximalIdentifier).region?.identifier == region
        }
        return (main.map { [$0] } ?? []) + (own.count == 1 ? own : [])
    }

    private static func unique(_ languages: [Language]) -> [Language] {
        var seen: Set<Language> = []
        return languages.filter { seen.insert($0).inserted }
    }
}
