import Foundation
import SorokaCore

/// Rule-based removal of hesitations and filler words — the zero-latency first stage of post-processing.
/// Pure hesitations ("э", "эээ", "мм", "uh") are always removed; discourse fillers ("ну", "типа", "как бы")
/// only when they stand alone between pauses/punctuation, because they are often meaningful.
public struct FillerRemover: Sendable {
    public var hesitationPatterns: [String] { didSet { rules = Rules(hesitationPatterns, discourseFillers) } }
    public var discourseFillers: [String] { didSet { rules = Rules(hesitationPatterns, discourseFillers) } }
    /// The patterns compiled once (`apply` runs on every segment and live partial).
    private var rules: Rules

    public static let russian = Self(
        hesitationPatterns: ["э+м*", "а{2,}м*", "м+", "хм+"],
        discourseFillers: ["ну", "типа", "как бы", "короче", "в общем", "значит", "это самое", "так сказать", "вот"],
        clauseStarters: ["что", "чтобы", "который", "которая", "которое", "которые", "когда", "если", "где", "как",
                         "потому", "так", "но", "а", "хотя", "пока", "раз", "ведь"]
    )

    public static let english = Self(
        hesitationPatterns: ["u+h+", "u+m+", "e+r+m*", "a+h+", "h+m+", "m{2,}"],
        discourseFillers: ["like", "you know", "i mean", "sort of", "kind of", "basically"],
        clauseStarters: ["that", "which", "who", "when", "if", "where", "because", "but", "so", "while", "although"]
    )

    /// Languages without rules of their own: only sounds that are no word in any of them (German «er», Portuguese «um»
    /// are words).
    public static let other = Self(hesitationPatterns: ["h+m{2,}", "m{2,}", "е{3,}", "м{2,}", "хм+"], discourseFillers: [])

    /// The rules for `language`; unknown (nil) gets Russian, the primary language.
    public static func `for`(_ language: Language?) -> Self {
        switch language {
        case .ru, nil: russian
        case .en: english
        default: other
        }
    }

    /// Words that keep the comma when a filler between commas is removed: "думаю, типа, что" → "думаю, что".
    public var clauseStarters: Set<String>

    public init(hesitationPatterns: [String], discourseFillers: [String], clauseStarters: Set<String> = []) {
        self.hesitationPatterns = hesitationPatterns
        self.discourseFillers = discourseFillers
        self.clauseStarters = clauseStarters
        rules = Rules(hesitationPatterns, discourseFillers)
    }

    /// Compiled patterns. `NSRegularExpression` is immutable and safe to match from any thread.
    private struct Rules: @unchecked Sendable {
        struct Filler {
            /// ", типа, что": captures the next word (`removeBetweenCommas`).
            var betweenCommas: NSRegularExpression?
            /// Filler isolated by punctuation or text boundaries: "Ну, давай" / "это, типа, важно".
            var isolated: NSRegularExpression?
            var trailing: NSRegularExpression?
        }

        var hesitation: NSRegularExpression?
        var fillers: [Filler]

        init(_ hesitationPatterns: [String], _ discourseFillers: [String]) {
            hesitation = Self.regex("(?<![\\p{L}\\p{N}])(?:\(hesitationPatterns.joined(separator: "|")))(?![\\p{L}\\p{N}])[,.…]*",
                                    caseInsensitive: true)
            fillers = discourseFillers.map { filler in
                let escaped = NSRegularExpression.escapedPattern(for: filler).replacingOccurrences(of: " ", with: "\\s+")
                return Filler(betweenCommas: Self.regex(",\\s*\(escaped)\\s*,\\s*([\\p{L}]+)", caseInsensitive: true),
                              isolated: Self.regex("(?:(?<=^)|(?<=[,.!?;:—–-]))\\s*\(escaped)\\s*,", caseInsensitive: true),
                              trailing: Self.regex(",\\s*\(escaped)\\s*(?=[.!?]|$)", caseInsensitive: true))
            }
        }

        /// The regex `String.replacingOccurrences(of:with:options: .regularExpression)` builds for `pattern`.
        static func regex(_ pattern: String, caseInsensitive: Bool) -> NSRegularExpression? {
            try? NSRegularExpression(pattern: pattern, options: caseInsensitive ? .caseInsensitive : [])
        }

        /// `text.replacingOccurrences(of: pattern, with: template, options: .regularExpression)` with the compiled
        /// pattern (same matching over the whole string, same template).
        static func replace(_ regex: NSRegularExpression?, in text: String, with template: String) -> String {
            guard let regex else { return text }
            return regex.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count),
                                                  withTemplate: template)
        }
    }

    public func apply(_ text: String, removeDiscourseFillers: Bool = true) -> String {
        var result = Rules.replace(rules.hesitation, in: text, with: "")
        if removeDiscourseFillers {
            for filler in rules.fillers {
                result = removeBetweenCommas(filler.betweenCommas, in: result)
                result = Rules.replace(filler.isolated, in: result, with: "")
                result = Rules.replace(filler.trailing, in: result, with: "")
            }
        }
        return Self.tidy(result)
    }

    /// ", типа, что" → ", что" (comma belongs to the clause); ", типа, важно" → " важно".
    func removeBetweenCommas(_ regex: NSRegularExpression?, in text: String) -> String {
        guard let regex else { return text }
        var result = text
        for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).reversed() {
            guard let whole = Range(match.range, in: result), let next = Range(match.range(at: 1), in: result) else { continue }
            let word = String(result[next])
            let separator = clauseStarters.contains(word.lowercased()) ? ", " : " "
            result.replaceSubrange(whole, with: separator + word)
        }
        return result
    }

    /// Normalizes whitespace/punctuation left behind by removals and re-capitalizes sentence starts.
    static func tidy(_ text: String) -> String {
        var s = text
        for (regex, template) in tidyRules.rules {
            s = Rules.replace(regex, in: s, with: template)
        }
        s = s.trimmingCharacters(in: .whitespaces)
        return capitalizeSentences(s)
    }

    /// `tidy`'s (pattern, template) rules, compiled once and applied in order.
    private static let tidyRules = TidyRules([
        ("\\s+", " "),
        ("\\s+([,.!?;:…])", "$1"),
        (",\\s*,+", ","),
        ("^[\\s,;:]+", ""),
        (",\\s*([.!?])", "$1"),
        ("([.!?])\\s*,", "$1"),
    ])

    private struct TidyRules: @unchecked Sendable {
        let rules: [(regex: NSRegularExpression?, template: String)]

        init(_ patterns: [(String, String)]) {
            rules = patterns.map { (Rules.regex($0.0, caseInsensitive: false), $0.1) }
        }
    }

    static func capitalizeSentences(_ s: String) -> String {
        var out = ""
        out.reserveCapacity(s.count)
        var capitalizeNext = true
        for ch in s {
            if capitalizeNext, ch.isLetter {
                out += ch.uppercased()
                capitalizeNext = false
            } else {
                out.append(ch)
                if ".!?".contains(ch) { capitalizeNext = true } else if !ch.isWhitespace { capitalizeNext = false }
            }
        }
        return out
    }
}
