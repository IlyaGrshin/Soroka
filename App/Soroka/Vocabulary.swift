import Foundation
import Observation
import SorokaText

/// The user's vocabulary for dictation: terms to boost in recognition (`GigaAMRNNTEngine.setBiasPhrases`),
/// replacements applied to recognized text ("ютуб → YouTube"), and optionally names/terms from the field being edited.
/// Everything stays on this Mac (UserDefaults).
@MainActor @Observable
final class Vocabulary {
    /// One phrase per line.
    var terms: String { didSet { save(terms, "vocabularyTerms") } }
    /// One "from → to" per line.
    var replacementsText: String { didSet { save(replacementsText, "vocabularyReplacements"); replacements = ReplacementMap(text: replacementsText) } }
    var useFieldText: Bool { didSet { UserDefaults.standard.set(useFieldText, forKey: "vocabularyFieldText") } }

    private(set) var replacements: ReplacementMap
    /// Phrases the recognizer could not encode (e.g. Latin words for the Russian model) — add a replacement instead.
    var rejected: [String] = []
    var activeCount = 0

    init() {
        let defaults = UserDefaults.standard
        terms = defaults.string(forKey: "vocabularyTerms") ?? ""
        let replacementsText = defaults.string(forKey: "vocabularyReplacements") ?? ""
        self.replacementsText = replacementsText
        useFieldText = defaults.object(forKey: "vocabularyFieldText") as? Bool ?? true
        replacements = ReplacementMap(text: replacementsText)
    }

    /// Phrases for the recognizer: own terms, replacement sources (so the model produces the form that gets replaced)
    /// and `context` terms (from the edited field). Deduplicated, own terms first.
    func phrases(context: [String] = []) -> [String] {
        let own = terms.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
        let sources = replacements.entries.map(\.from)
        var seen = Set<String>()
        return (own + sources + context).filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
    }

    private func save(_ value: String, _ key: String) { UserDefaults.standard.set(value, forKey: key) }
}
