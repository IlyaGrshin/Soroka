import Foundation
import SorokaCore

/// Snippets: a spoken phrase («мой имейл», «моя подпись») becomes prepared text, inserted exactly as written (several
/// lines, any case and punctuation). Runs last, on text already through replacements and `InsertionFormatter`, so
/// neither the style nor the replacements touch the snippet's text; the phrase is matched there as whole words,
/// case-insensitively, with ё = е and commas allowed between its words (the recognizer's), in any case form of its
/// Russian words (`PhraseForms`: «пришлите на мою почту» for «моя почта»), and also in the form the replacements
/// turned it into (`init(_:replacements:)`). The longest phrase wins where they overlap.
/// A phrase said as a sentence of its own at the end («…спасибо. Моя подпись.») loses the recognizer's period: the
/// snippet ends as written. Inside or at the end of a longer sentence the punctuation around it stays («пишите на мой
/// имейл, отвечу» → «пишите на ivan@example.com, отвечу»).
public struct SnippetExpander: Sendable {
    public struct Snippet: Sendable, Equatable {
        public var phrase: String
        public var text: String

        public init(phrase: String, text: String) {
            self.phrase = phrase
            self.text = text
        }
    }

    public static let none = Self([])

    /// Phrases as typed (for the recognizer's phrase list).
    public let phrases: [String]
    /// Texts in the order of the regex's groups (one group per phrase form, longest first).
    private let texts: [String]
    private let regex: NSRegularExpression?
    /// Each phrase form as patterns of its words (live insertion holds back a run that starts one).
    private let wordPatterns: [[NSRegularExpression]]

    /// `replacements`: what the replacements make of a phrase («мой имейл» → «мой email» with a built-in
    /// replacement): that form is matched too.
    public init(_ snippets: [Snippet], replacements: (String) -> String = { $0 }) {
        var seen = Set<String>()
        var phrases: [String] = []
        var forms: [(words: [String], text: String)] = []
        for snippet in snippets {
            let text = snippet.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let words = Self.words(snippet.phrase)
            guard !words.isEmpty, !text.isEmpty, seen.insert(words.joined(separator: " ")).inserted else { continue }
            phrases.append(snippet.phrase)
            forms.append((words, text))
            let replaced = Self.words(replacements(snippet.phrase))
            if !replaced.isEmpty, seen.insert(replaced.joined(separator: " ")).inserted { forms.append((replaced, text)) }
        }
        forms.sort { $0.words.joined(separator: " ").count > $1.words.joined(separator: " ").count }
        self.phrases = phrases
        texts = forms.map(\.text)
        let patterns = forms.map { $0.words.map(PhraseForms.pattern) }
        wordPatterns = patterns.map { words in words.compactMap { try? NSRegularExpression(pattern: "^(?:\($0))$", options: [.caseInsensitive]) } }
        let alternatives = patterns.map { "(" + $0.joined(separator: "[\\s,]+") + ")" }
        regex = alternatives.isEmpty ? nil : try? NSRegularExpression(
            pattern: "(?<![\\p{L}\\p{N}])(?:\(alternatives.joined(separator: "|")))(?![\\p{L}\\p{N}])",
            options: [.caseInsensitive])
    }

    public var isEmpty: Bool { texts.isEmpty }

    public func apply(_ text: String) -> String {
        guard let regex else { return text }
        var result = text
        for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).reversed() {
            guard let group = (1..<match.numberOfRanges).first(where: { match.range(at: $0).location != NSNotFound }),
                  var range = Range(match.range, in: result) else { continue }
            // A sentence of its own at the very end: the recognizer's closing mark goes.
            let rest = result[range.upperBound...]
            let mark = rest.prefix { ".!?…".contains($0) }
            if !mark.isEmpty, rest.dropFirst(mark.count).allSatisfy(\.isWhitespace), Self.startsSentence(range.lowerBound, in: result) {
                range = range.lowerBound..<result.index(range.upperBound, offsetBy: mark.count)
            }
            result.replaceSubrange(range, with: texts[group - 1])
        }
        return result
    }

    /// The last words of `words` (as dictated, with punctuation) are a proper beginning of a phrase, in any of its
    /// forms: live insertion waits for the next word before inserting them.
    public func startsPhrase(_ words: [String]) -> Bool {
        let tail = words.suffix(8).map { WordKey.make($0) }.filter { !$0.isEmpty }
        for phrase in wordPatterns where phrase.count > 1 {
            for k in 1..<min(phrase.count, tail.count + 1) {
                let run = tail.suffix(k)
                if zip(run, phrase.prefix(k)).allSatisfy({ word, pattern in
                    pattern.firstMatch(in: word, range: NSRange(word.startIndex..., in: word)) != nil
                }) { return true }
            }
        }
        return false
    }

    /// At the start of the text or after a sentence's end (. ! ? … or a line break, then spaces).
    static func startsSentence(_ index: String.Index, in text: String) -> Bool {
        let before = text[..<index].reversed().drop { $0 == " " }
        guard let last = before.first else { return true }
        return ".!?…\n".contains(last)
    }

    /// Lowercased words of a phrase, ё = е, without punctuation.
    static func words(_ phrase: String) -> [String] {
        WordKey.folded(phrase).split { $0.isWhitespace || $0 == "," }.map { $0.filter { $0.isLetter || $0.isNumber } }.filter { !$0.isEmpty }
    }
}

/// Case forms of the words of a Russian phrase, as regex patterns, without a morphological dictionary: possessive and
/// demonstrative pronouns from a table, nouns and adjectives by their ending (singular cases, plus the plural for
/// a plural word). Short words (prepositions), Latin words and numbers match only as typed. Loose on purpose: a
/// phrase matches only as a whole, so a form that is not a real word costs nothing.
enum PhraseForms {
    /// A word (lowercased, ё = е) → a pattern for its forms, ё = е.
    static func pattern(_ word: String) -> String {
        yo(alternatives(word))
    }

    private static func alternatives(_ word: String) -> String {
        let escaped = NSRegularExpression.escapedPattern(for: word)
        guard word.count > 2, word.allSatisfy({ ("а"..."я").contains($0) }) else { return escaped }
        for (stem, forms) in pronouns where word.hasPrefix(stem) && forms.contains(String(word.dropFirst(stem.count))) {
            return stem + group(forms)
        }
        guard word.count > 3 else { return escaped }
        for (ending, forms) in endings where word.hasSuffix(ending) && word.count - ending.count >= 3 {
            return NSRegularExpression.escapedPattern(for: String(word.dropLast(ending.count))) + group(forms)
        }
        // A consonant at the end: a masculine noun (имейл, адрес, телефон).
        return escaped + group(["", "а", "у", "ом", "ем", "е", "ы", "и", "ов", "ам", "ами", "ах"])
    }

    private static func group(_ forms: [String]) -> String { "(?:" + forms.joined(separator: "|") + ")" }

    private static func yo(_ pattern: String) -> String { pattern.replacingOccurrences(of: "е", with: "[её]") }

    private static let pronounForms = ["й", "я", "е", "и", "его", "ему", "им", "ем", "ю", "ей", "их", "ими"]
    private static let possessiveForms = ["", "а", "е", "и", "его", "ему", "им", "ем", "у", "ей", "их", "ими"]

    /// Stem → endings, ё read as е («моём» = «моем»).
    private static let pronouns: [(String, [String])] = [
        ("мо", pronounForms), ("тво", pronounForms), ("сво", pronounForms),
        ("наш", possessiveForms), ("ваш", possessiveForms),
        ("эт", ["от", "а", "о", "и", "ого", "ому", "им", "ом", "у", "ой", "их", "ими"]),
    ]

    private static let adjective = ["ый", "ий", "ой", "ого", "его", "ому", "ему", "ым", "им", "ом", "ем", "ая", "яя", "ую",
                                    "юю", "ей", "ое", "ее", "ые", "ие", "ых", "их", "ыми", "ими"]

    /// Ending of the typed form → the endings of all its forms; longest endings first.
    private static let endings: [(String, [String])] = [
        ("ый", adjective), ("ий", adjective), ("ой", adjective), ("ая", adjective), ("яя", adjective),
        ("ое", adjective), ("ее", adjective),
        ("ие", ["ие", "ия", "ию", "ием", "ии", "ия", "ий", "иям", "иями", "иях"]),
        ("ия", ["ия", "ии", "ию", "ией", "ий", "иям", "иями", "иях"]),
        ("ь", ["ь", "я", "ю", "ем", "е", "и", "ью", "ей", "ям", "ями", "ях"]),
        ("й", ["й", "я", "ю", "ем", "е", "и", "ев", "ям", "ями", "ях"]),
        ("а", ["а", "ы", "и", "е", "у", "ой", "ою", "ам", "ами", "ах"]),
        ("я", ["я", "и", "е", "ю", "ей", "ею", "ям", "ями", "ях"]),
        ("о", ["о", "а", "у", "ом", "е", "ам", "ами", "ах"]),
        ("е", ["е", "я", "ю", "ем", "и", "ям", "ями", "ях"]),
        ("ы", ["ы", "ов", "ам", "ами", "ах"]),
        ("и", ["и", "ей", "ов", "ям", "ями", "ях", "ам", "ами", "ах"]),
    ]
}
