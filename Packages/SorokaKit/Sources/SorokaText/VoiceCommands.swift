import Foundation
import SorokaCore

/// Spoken formatting: «новая строка», «новый абзац», «новый пункт», «открой кавычки … закрой кавычки», «открой
/// скобку … закрой скобку» (and English «new line», «open quote»…). Only phrases of two words or more: one-word
/// «точка», «тире» are ordinary words too, and the recognizer punctuates by itself. Phrases match in any case form
/// (`PhraseMatcher`: «с новой строки», «новую строку»).
///
/// Runs on formatted text (after replacements and `InsertionFormatter`, before snippets), so the style never strips
/// what a command inserts. The recognizer's punctuation around a command goes: «Привет, новая строка, как дела» →
/// «Привет⏎Как дела» (a line starts with a capital when the style has capitals). A line break is the character
/// `\n` (a soft break in messengers, where Return would send). A list item is a line break and «• » (only «• » at the
/// start of a line). Quotes and brackets hug the text inside: «он сказал открой кавычки привет закрой кавычки» →
/// «он сказал «привет»».
public struct VoiceCommands: Sendable {
    public enum Action: Sendable, CaseIterable {
        case newLine, paragraph, listItem, openQuote, closeQuote, openParen, closeParen
    }

    public static let none = Self(phrases: [], quotes: ("«", "»"))

    private let actions: [Action]
    private let matcher: PhraseMatcher
    private let quotes: (open: String, close: String)

    init(phrases: [(Action, String)], quotes: (String, String)) {
        actions = phrases.map(\.0)
        matcher = PhraseMatcher(phrases.map { PhraseMatcher.words($0.1) })
        self.quotes = quotes
    }

    /// The commands of `language` (nil: Russian, the primary language); only Russian and English have them.
    public static func `for`(_ language: Language?) -> Self {
        switch language {
        case .ru, nil: russian
        case .en: english
        default: none
        }
    }

    public static let russian = Self(phrases: [
        (.newLine, "новая строка"), (.newLine, "с новой строки"), (.newLine, "перенос строки"),
        (.paragraph, "новый абзац"), (.paragraph, "с нового абзаца"), (.paragraph, "с красной строки"),
        (.listItem, "новый пункт"), (.listItem, "следующий пункт"),
        (.openQuote, "открыть кавычки"), (.openQuote, "открой кавычки"), (.openQuote, "открываем кавычки"),
        (.openQuote, "кавычки открываются"),
        (.closeQuote, "закрыть кавычки"), (.closeQuote, "закрой кавычки"), (.closeQuote, "закрываем кавычки"),
        (.closeQuote, "кавычки закрываются"),
        (.openParen, "открыть скобку"), (.openParen, "открой скобку"), (.openParen, "открываем скобку"),
        (.openParen, "скобка открывается"),
        (.closeParen, "закрыть скобку"), (.closeParen, "закрой скобку"), (.closeParen, "закрываем скобку"),
        (.closeParen, "скобка закрывается"),
    ], quotes: ("«", "»"))

    public static let english = Self(phrases: [
        (.newLine, "new line"), (.newLine, "next line"),
        (.paragraph, "new paragraph"), (.paragraph, "next paragraph"),
        (.listItem, "new item"), (.listItem, "next item"), (.listItem, "new bullet"),
        (.openQuote, "open quote"), (.openQuote, "open quotes"), (.openQuote, "begin quote"),
        (.closeQuote, "close quote"), (.closeQuote, "close quotes"), (.closeQuote, "end quote"),
        (.openParen, "open paren"), (.openParen, "open parenthesis"), (.openParen, "open bracket"),
        (.closeParen, "close paren"), (.closeParen, "close parenthesis"), (.closeParen, "close bracket"),
    ], quotes: ("“", "”"))

    /// `text` (formatted) with its commands carried out. `preceding`: the field's text left of it (a list item at the
    /// start of a line needs no break); `capitalize`: a new line starts with a capital (`TextStyle.capitalization`).
    public func apply(_ text: String, preceding: String?, capitalize: Bool) -> String {
        var result = text
        for match in matcher.matches(in: text).reversed() {
            let action = actions[match.phrase]
            var before = String(result[..<match.range.lowerBound])
            var after = String(result[match.range.upperBound...])
            let leadingSpace = before.last?.isWhitespace == true
            before = String(before.reversed().drop(while: \.isWhitespace).reversed())
            let inserted: String
            switch action {
            case .newLine, .paragraph, .listItem:
                // A comma before a line break is the recognizer's pause, not the user's.
                if before.last.map({ ",;".contains($0) }) == true { before.removeLast() }
                after = String(after.drop { ".,;:!?…".contains($0) }.drop(while: \.isWhitespace))
                if capitalize, let first = after.first, first.isLowercase { after = first.uppercased() + after.dropFirst() }
                let lineStart = before.isEmpty ? (preceding ?? "").last.map { $0 == "\n" } ?? true : before.last == "\n"
                inserted = switch action {
                case .newLine: "\n"
                case .paragraph: "\n\n"
                default: lineStart ? "• " : "\n• "
                }
            case .openQuote, .openParen:
                if before.last.map({ ",;".contains($0) }) == true { before.removeLast() }
                if before.isEmpty {
                    if leadingSpace { before = " " }
                } else if !"\n([«“".contains(before.last!) {
                    before += " "
                }
                after = String(after.drop { ",.:;".contains($0) }.drop(while: \.isWhitespace))
                inserted = action == .openQuote ? quotes.open : "("
            case .closeQuote, .closeParen:
                if before.last.map({ ",;:".contains($0) }) == true { before.removeLast() }
                inserted = action == .closeQuote ? quotes.close : ")"
            }
            result = before + inserted + after
        }
        return result
    }

    /// How many commands `text` holds (telemetry: a count, never the text).
    public func count(in text: String) -> Int { matcher.matches(in: text).count }

    /// Live insertion waits on the start of a command («новая», «открой»).
    public func startsPhrase(_ words: [String]) -> Bool { matcher.startsPhrase(words) }
}
