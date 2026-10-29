import Foundation
import Observation
import SorokaMetrics
import SorokaText

/// The user's vocabulary for dictation: terms to boost in recognition (`GigaAMRNNTEngine.setBiasPhrases`),
/// replacements applied to recognized text ("ютуб → YouTube"), and optionally names/terms from the field being edited.
/// Pairs learned from the user's corrections (`CorrectionMemory`) are kept apart from the typed lists and merged into
/// `phrases()` and `replacements` after them (the user's own entries win). The built-in design/development vocabulary
/// (`BuiltinVocabulary`, on by default) comes last: its replacements after everything else, minus any whose key is one
/// of the user's own or learned terms, and its phrases in `builtinPhrases` (a lighter bias weight). It is never written
/// into the user's lists. Everything stays on this Mac (UserDefaults).
@MainActor @Observable
final class Vocabulary {
    /// One phrase per line.
    var terms: String { didSet { save(terms, SettingsKey.vocabularyTerms); rebuildReplacements() } }
    /// One "from → to" per line.
    var replacementsText: String { didSet { save(replacementsText, SettingsKey.vocabularyReplacements); rebuildReplacements() } }
    /// Settings → Словарь → «Сниппеты»: a phrase said becomes the prepared text (`SnippetExpander`).
    var snippets: [SnippetExpander.Snippet] { didSet { saveSnippets(); rebuildReplacements() } }
    /// Settings → Словарь → «Словарь для дизайна и разработки».
    var usesBuiltin: Bool {
        didSet { UserDefaults.standard.set(usesBuiltin, forKey: SettingsKey.vocabularyBuiltin); rebuildReplacements() }
    }
    /// Built-in entries (`BuiltinVocabulary.Entry.id`) and terms the user switched off.
    private(set) var builtinDisabled: Set<String>
    var useFieldText: Bool { didSet { UserDefaults.standard.set(useFieldText, forKey: SettingsKey.vocabularyFieldText) } }
    /// Settings → Словарь → «Учиться на ваших исправлениях».
    var learnsFromCorrections: Bool {
        didSet { UserDefaults.standard.set(learnsFromCorrections, forKey: SettingsKey.vocabularyLearnFromCorrections) }
    }

    private(set) var replacements: ReplacementMap
    /// `snippets` ready for dictation (also matching the form the replacements make of a phrase).
    private(set) var snippetExpander = SnippetExpander.none
    /// Words whose case dictation keeps when «Начинать с заглавной буквы» is off (`TextStyle.keepCase`, as that type
    /// normalizes them): the own and learned terms and every replacement target («YouTube», «Мкртчян»). Rebuilt with
    /// `replacements`, not per dictation.
    private(set) var keepCase: Set<String> = []
    /// Pairs from the user's corrections: candidates, added and removed (blocked) ones. Words only.
    private(set) var learned: CorrectionMemory
    /// Phrases the recognizer could not encode (e.g. Latin words for the Russian model) — add a replacement instead.
    var rejected: [String] = []
    var activeCount = 0

    init() {
        let defaults = UserDefaults.standard
        terms = defaults.string(forKey: SettingsKey.vocabularyTerms) ?? ""
        replacementsText = defaults.string(forKey: SettingsKey.vocabularyReplacements) ?? ""
        useFieldText = defaults.object(forKey: SettingsKey.vocabularyFieldText) as? Bool ?? true
        learnsFromCorrections = defaults.object(forKey: SettingsKey.vocabularyLearnFromCorrections) as? Bool ?? true
        usesBuiltin = defaults.object(forKey: SettingsKey.vocabularyBuiltin) as? Bool ?? true
        builtinDisabled = Set(defaults.stringArray(forKey: SettingsKey.vocabularyBuiltinOff) ?? [])
        learned = CorrectionMemory.load(from: defaults, key: SettingsKey.vocabularyLearned)
        snippets = (defaults.array(forKey: SettingsKey.vocabularySnippets) as? [[String: String]] ?? []).map {
            SnippetExpander.Snippet(phrase: $0["phrase"] ?? "", text: $0["text"] ?? "")
        }
        replacements = ReplacementMap([String: String]())
        rebuildReplacements()
    }

    /// Phrases for the recognizer: own terms, learned terms, sources of the own and learned replacements and snippet
    /// phrases (so the model produces the form that gets replaced) and `context` terms (from the edited field).
    /// Deduplicated, own terms first.
    func phrases(context: [String] = []) -> [String] {
        let sources = (ownReplacements + learned.replacements).map(\.from) + snippetExpander.phrases
        var seen = Set<String>()
        return (ownTerms + learned.terms + sources + context).filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
    }

    /// Phrases of the built-in design/development vocabulary (empty when it is off), for a lighter bias weight.
    var builtinPhrases: [String] {
        usesBuiltin ? BuiltinVocabulary.biasPhrases(disabled: builtinDisabled) : []
    }

    func isBuiltinEnabled(_ id: String) -> Bool { !builtinDisabled.contains(id) }

    /// Switches one built-in entry or term on or off (Settings → Словарь → the built-in list).
    func setBuiltin(_ id: String, enabled: Bool) {
        if enabled { builtinDisabled.remove(id) } else { builtinDisabled.insert(id) }
        UserDefaults.standard.set(builtinDisabled.sorted(), forKey: SettingsKey.vocabularyBuiltinOff)
        rebuildReplacements()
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

    private var ownReplacements: [(from: String, to: String)] { ReplacementMap.parse(replacementsText) }

    /// The user's replacements first (they win on the same key), then the learned ones, then the built-in ones whose
    /// key is not one of the user's own or learned terms (a term «Котлин» keeps the built-in «котлин → Kotlin» away).
    /// Also rebuilds `keepCase` (every change of the terms, replacements or learned pairs comes through here).
    private func rebuildReplacements() {
        let user = (ownReplacements + learned.replacements).map { ReplacementMap.Rule(from: $0.from, to: $0.to) }
        var builtin: [ReplacementMap.Rule] = []
        if usesBuiltin {
            let userTerms = Set((ownTerms + learned.terms).map(ReplacementMap.key))
            builtin = BuiltinVocabulary.rules(disabled: builtinDisabled).filter { !userTerms.contains(ReplacementMap.key($0.from)) }
        }
        replacements = ReplacementMap(rules: user + builtin)
        snippetExpander = SnippetExpander(snippets, replacements: replacements.apply)
        keepCase = TextStyle(keepCase: ownTerms + learned.terms + replacements.entries.map(\.to)).keepCase
    }

    private func saveSnippets() {
        UserDefaults.standard.set(snippets.map { ["phrase": $0.phrase, "text": $0.text] }, forKey: SettingsKey.vocabularySnippets)
    }

    private func saveLearned() {
        learned.save(to: .standard, key: SettingsKey.vocabularyLearned)
    }

    private func save(_ value: String, _ key: String) { UserDefaults.standard.set(value, forKey: key) }
}
