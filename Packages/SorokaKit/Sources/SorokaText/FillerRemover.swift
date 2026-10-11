import Foundation
import SorokaCore

/// Rule-based removal of hesitations and filler words — the zero-latency first stage of post-processing.
/// Pure hesitations ("э", "эээ", "мм", "uh") are always removed; discourse fillers ("ну", "типа", "как бы")
/// only when they stand alone between pauses/punctuation, because they are often meaningful.
public struct FillerRemover: Sendable {
    public var hesitationPatterns: [String]
    public var discourseFillers: [String]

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

    /// The rules for `language`; unknown (nil) gets Russian, the primary language.
    public static func `for`(_ language: Language?) -> Self {
        language == .en ? english : russian
    }

    /// Words that keep the comma when a filler between commas is removed: "думаю, типа, что" → "думаю, что".
    public var clauseStarters: Set<String>

    public init(hesitationPatterns: [String], discourseFillers: [String], clauseStarters: Set<String> = []) {
        self.hesitationPatterns = hesitationPatterns
        self.discourseFillers = discourseFillers
        self.clauseStarters = clauseStarters
    }

    public func apply(_ text: String, removeDiscourseFillers: Bool = true) -> String {
        var result = text
        let hesitation = "(?<![\\p{L}\\p{N}])(?:\(hesitationPatterns.joined(separator: "|")))(?![\\p{L}\\p{N}])[,.…]*"
        result = result.replacingOccurrences(of: hesitation, with: "", options: [.regularExpression, .caseInsensitive])
        if removeDiscourseFillers {
            for filler in discourseFillers {
                let escaped = NSRegularExpression.escapedPattern(for: filler).replacingOccurrences(of: " ", with: "\\s+")
                result = removeBetweenCommas(escaped, in: result)
                // Filler isolated by punctuation or text boundaries: "Ну, давай" / "это, типа, важно".
                let isolated = "(?:(?<=^)|(?<=[,.!?;:—–-]))\\s*\(escaped)\\s*,"
                result = result.replacingOccurrences(of: isolated, with: "", options: [.regularExpression, .caseInsensitive])
                let trailing = ",\\s*\(escaped)\\s*(?=[.!?]|$)"
                result = result.replacingOccurrences(of: trailing, with: "", options: [.regularExpression, .caseInsensitive])
            }
        }
        return Self.tidy(result)
    }

    /// ", типа, что" → ", что" (comma belongs to the clause); ", типа, важно" → " важно".
    func removeBetweenCommas(_ escapedFiller: String, in text: String) -> String {
        guard let regex = try? NSRegularExpression(pattern: ",\\s*\(escapedFiller)\\s*,\\s*([\\p{L}]+)", options: .caseInsensitive) else {
            return text
        }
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
        let rules: [(String, String)] = [
            ("\\s+", " "),
            ("\\s+([,.!?;:…])", "$1"),
            (",\\s*,+", ","),
            ("^[\\s,;:]+", ""),
            (",\\s*([.!?])", "$1"),
            ("([.!?])\\s*,", "$1"),
        ]
        for (pattern, template) in rules {
            s = s.replacingOccurrences(of: pattern, with: template, options: .regularExpression)
        }
        s = s.trimmingCharacters(in: .whitespaces)
        return capitalizeSentences(s)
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
