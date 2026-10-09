import Foundation
import Observation
import SorokaMetrics
import SorokaText

/// The user's vocabulary for dictation: terms to boost in recognition (`GigaAMRNNTEngine.setBiasPhrases`),
/// replacements applied to recognized text ("ютуб → YouTube"), and optionally names/terms from the field being edited.
/// Pairs learned from the user's corrections (`CorrectionMemory`) are kept apart from the typed lists and merged into
/// `phrases()` and `replacements` after them (the user's own entries win). Everything stays on this Mac (UserDefaults).
@MainActor @Observable
final class Vocabulary {
    /// One phrase per line.
    var terms: String { didSet { save(terms, "vocabularyTerms") } }
    /// One "from → to" per line.
    var replacementsText: String { didSet { save(replacementsText, "vocabularyReplacements"); rebuildReplacements() } }
    var useFieldText: Bool { didSet { UserDefaults.standard.set(useFieldText, forKey: "vocabularyFieldText") } }
    /// Settings → Словарь → «Учиться на ваших исправлениях».
    var learnsFromCorrections: Bool {
        didSet { UserDefaults.standard.set(learnsFromCorrections, forKey: Self.learnKey) }
    }

    private(set) var replacements: ReplacementMap
    /// Pairs from the user's corrections: candidates, added and removed (blocked) ones. Words only.
    private(set) var learned: CorrectionMemory
    /// Phrases the recognizer could not encode (e.g. Latin words for the Russian model) — add a replacement instead.
    var rejected: [String] = []
    var activeCount = 0

    private static let learnKey = "vocabularyLearnFromCorrections"
    private static let learnedKey = "vocabularyLearned"

    init() {
        let defaults = UserDefaults.standard
        terms = defaults.string(forKey: "vocabularyTerms") ?? ""
        replacementsText = defaults.string(forKey: "vocabularyReplacements") ?? ""
        useFieldText = defaults.object(forKey: "vocabularyFieldText") as? Bool ?? true
        learnsFromCorrections = defaults.object(forKey: Self.learnKey) as? Bool ?? true
        let memory = CorrectionMemory.load(from: defaults, key: Self.learnedKey)
        learned = memory
        replacements = Self.merged(defaults.string(forKey: "vocabularyReplacements") ?? "", memory)
    }

    /// Phrases for the recognizer: own terms, learned terms, replacement sources (so the model produces the form that
    /// gets replaced) and `context` terms (from the edited field). Deduplicated, own terms first.
    func phrases(context: [String] = []) -> [String] {
        let sources = replacements.entries.map(\.from)
        var seen = Set<String>()
        return (ownTerms + learned.terms + sources + context).filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
    }

    /// What one corrected dictation did to the learned vocabulary (Dev diagnostics show it).
    enum LearnResult: Equatable {
        case disabled
        /// No substitution passed `CorrectionDiff`'s filter (grammar, a rewrite, not alike).
        case noCandidate
        /// Every pair is already in the vocabulary or was removed by the user.
        case known
        /// The pair seen most often so far: `count` of `CorrectionMemory.confirmations`.
        case counted(Int)
        case learned(Int)
    }

    /// A dictated span and the user's correction of it (`CorrectionReadback`): counts the substitutions and adds the
    /// ones seen `CorrectionMemory.confirmations` times. Pending candidates are saved at once (a relaunch must not
    /// lose the first sighting).
    @discardableResult
    func learn(inserted: String, corrected: String) -> LearnResult {
        guard learnsFromCorrections else { return .disabled }
        let pairs = CorrectionDiff.pairs(inserted: inserted, corrected: corrected)
        guard !pairs.isEmpty else { return .noCandidate }
        let own = ReplacementMap(text: replacementsText)
        let ownSources = Set(own.entries.map { ReplacementMap.key($0.from) })
        let knownTerms = Set(ownTerms.map { $0.lowercased() })
        let added = learned.observe(pairs, now: Date()) { pair in
            let replacementKnown = pair.replacement.map { ownSources.contains(ReplacementMap.key($0.from)) } ?? true
            let termKnown = pair.term.map { knownTerms.contains($0.lowercased()) } ?? true
            return replacementKnown && termKnown
        }
        if !added.isEmpty {
            rebuildReplacements()
            for _ in added { PerfRecorder.shared.record("dictation.vocab_learned", 1) } // events: one per pair
        }
        saveLearned()
        if !added.isEmpty { return .learned(added.count) }
        return pairs.compactMap { learned.count(of: $0) }.max().map(LearnResult.counted) ?? .known
    }

    /// Removes an added pair; it is never added again.
    func removeLearned(_ pair: CorrectionPair) {
        learned.remove(pair)
        rebuildReplacements()
        saveLearned()
    }

    private var ownTerms: [String] {
        terms.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
    }

    private func rebuildReplacements() { replacements = Self.merged(replacementsText, learned) }

    /// The user's replacements first (they win on the same key), then the learned ones.
    private static func merged(_ text: String, _ memory: CorrectionMemory) -> ReplacementMap {
        ReplacementMap(ReplacementMap(text: text).entries + memory.replacements)
    }

    private func saveLearned() {
        learned.save(to: .standard, key: Self.learnedKey)
    }

    private func save(_ value: String, _ key: String) { UserDefaults.standard.set(value, forKey: key) }
}
