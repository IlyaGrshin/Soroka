import Contacts
import Foundation
import Observation
import SorokaText

/// The user's vocabulary for dictation: terms to boost in recognition (`GigaAMRNNTEngine.setBiasPhrases`),
/// replacements applied to recognized text ("ютуб → YouTube"), and optional automatic sources — contact names
/// and names/terms from the field being edited. Everything stays on this Mac (UserDefaults, Contacts read locally).
@MainActor @Observable
final class Vocabulary {
    /// One phrase per line.
    var terms: String { didSet { save(terms, "vocabularyTerms") } }
    /// One "from → to" per line.
    var replacementsText: String { didSet { save(replacementsText, "vocabularyReplacements"); replacements = ReplacementMap(text: replacementsText) } }
    var useContacts: Bool { didSet { UserDefaults.standard.set(useContacts, forKey: "vocabularyContacts"); Task { await reloadContacts() } } }
    var useFieldText: Bool { didSet { UserDefaults.standard.set(useFieldText, forKey: "vocabularyFieldText") } }

    private(set) var replacements: ReplacementMap
    private(set) var contactNames: [String] = []
    private(set) var contactsDenied = false
    /// Phrases the recognizer could not encode (e.g. Latin words for the Russian model) — add a replacement instead.
    var rejected: [String] = []
    var activeCount = 0

    init() {
        let defaults = UserDefaults.standard
        terms = defaults.string(forKey: "vocabularyTerms") ?? ""
        replacementsText = defaults.string(forKey: "vocabularyReplacements") ?? ""
        useContacts = defaults.bool(forKey: "vocabularyContacts")
        useFieldText = defaults.object(forKey: "vocabularyFieldText") as? Bool ?? true
        replacements = ReplacementMap(text: defaults.string(forKey: "vocabularyReplacements") ?? "")
        Task { await reloadContacts() }
    }

    /// Phrases for the recognizer: own terms, replacement sources (so the model produces the form that gets replaced),
    /// contact names and `context` terms (from the edited field). Deduplicated, own terms first.
    func phrases(context: [String] = []) -> [String] {
        let own = terms.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
        let sources = replacements.entries.map(\.from)
        var seen = Set<String>()
        return (own + sources + contactNames + context).filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
    }

    private func reloadContacts() async {
        guard useContacts else { contactNames = []; return }
        let store = CNContactStore()
        do {
            guard try await store.requestAccess(for: .contacts) else { contactsDenied = true; contactNames = []; return }
            contactsDenied = false
            // Only names are read; nothing else from the address book is touched.
            contactNames = try await Task.detached(priority: .utility) {
                let store = CNContactStore()
                var names = Set<String>()
                let keys = [CNContactGivenNameKey, CNContactFamilyNameKey] as [CNKeyDescriptor]
                try store.enumerateContacts(with: CNContactFetchRequest(keysToFetch: keys)) { contact, _ in
                    for name in [contact.givenName, contact.familyName] where name.count >= 2 { names.insert(name) }
                }
                return names.sorted()
            }.value
        } catch {
            contactsDenied = true
            contactNames = []
        }
    }

    private func save(_ value: String, _ key: String) { UserDefaults.standard.set(value, forKey: key) }
}
