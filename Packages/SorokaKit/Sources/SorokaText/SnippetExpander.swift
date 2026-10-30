import Foundation
import SorokaCore

/// Snippets: a spoken phrase («мой имейл», «моя подпись») becomes prepared text, inserted exactly as written (several
/// lines, any case and punctuation). Runs last, on text already through replacements, `InsertionFormatter` and
/// `VoiceCommands`, so none of them touch the snippet's text; the phrase is matched there by `PhraseMatcher` (whole
/// words, any case form of its Russian words: «пришлите на мою почту» for «моя почта»), and also in the form the
/// replacements turned it into (`init(_:replacements:)`).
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
    /// Texts in `matcher`'s phrase order.
    private let texts: [String]
    private let matcher: PhraseMatcher

    /// `replacements`: what the replacements make of a phrase («мой имейл» → «мой email» with a built-in
    /// replacement): that form is matched too.
    public init(_ snippets: [Snippet], replacements: (String) -> String = { $0 }) {
        var seen = Set<String>()
        var phrases: [String] = []
        var forms: [(words: [String], text: String)] = []
        for snippet in snippets {
            let text = snippet.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let words = PhraseMatcher.words(snippet.phrase)
            guard !words.isEmpty, !text.isEmpty, seen.insert(words.joined(separator: " ")).inserted else { continue }
            phrases.append(snippet.phrase)
            forms.append((words, text))
            let replaced = PhraseMatcher.words(replacements(snippet.phrase))
            if !replaced.isEmpty, seen.insert(replaced.joined(separator: " ")).inserted { forms.append((replaced, text)) }
        }
        self.phrases = phrases
        texts = forms.map(\.text)
        matcher = PhraseMatcher(forms.map(\.words))
    }

    public var isEmpty: Bool { texts.isEmpty }

    public func apply(_ text: String) -> String {
        var result = text
        for match in matcher.matches(in: text).reversed() {
            var range = match.range
            // A sentence of its own at the very end: the recognizer's closing mark goes.
            let rest = result[range.upperBound...]
            let mark = rest.prefix { ".!?…".contains($0) }
            if !mark.isEmpty, rest.dropFirst(mark.count).allSatisfy(\.isWhitespace), PhraseMatcher.startsSentence(range.lowerBound, in: result) {
                range = range.lowerBound..<result.index(range.upperBound, offsetBy: mark.count)
            }
            result.replaceSubrange(range, with: texts[match.phrase])
        }
        return result
    }

    /// How many snippet phrases `text` holds (telemetry: a count, never the text).
    public func count(in text: String) -> Int { matcher.matches(in: text).count }

    /// Live insertion waits on the start of a phrase (`PhraseMatcher.startsPhrase`).
    public func startsPhrase(_ words: [String]) -> Bool { matcher.startsPhrase(words) }
}
