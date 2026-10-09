import Foundation

/// User replacements applied to recognized text: "ютуб" → "YouTube", "джира" → "Jira", "соль ка" → "Solka".
/// Keys match whole words (one or several, any whitespace between them), case-insensitively and with ё = е; the longest
/// key wins where keys overlap, and the first rule wins for the same key. A rule may require the word right before the
/// match (`Rule.after`: «в джейсоне» → «в JSON», but «Джейсон Стэйтем» stays) or forbid one (`Rule.notAfter`).
/// A replacement whose first word is all lowercase is capitalized when the matched text was (sentence start; an
/// all-caps match such as «NPM» does not count); one with capitals in its first word («iOS», «macOS») is kept as is.
/// Complements decoder-side biasing (`GigaAMRNNTEngine.setBiasPhrases`), which can only make the model prefer
/// spellings it can produce.
public struct ReplacementMap: Sendable {
    public struct Rule: Sendable, Equatable {
        public var from: String
        public var to: String
        /// Words (`ReplacementMap.key` form) one of which must come right before the match, separated by whitespace
        /// only; nil = anywhere.
        public var after: Set<String>?
        /// Words right before which the rule does not apply («остров Котлин» stays).
        public var notAfter: Set<String>

        public init(from: String, to: String, after: Set<String>? = nil, notAfter: Set<String> = []) {
            self.from = from
            self.to = to
            self.after = after
            self.notAfter = notAfter
        }

        func applies(after word: String) -> Bool {
            let previous = ReplacementMap.key(word)
            return (after?.contains(previous) ?? true) && !notAfter.contains(previous)
        }
    }

    public let entries: [(from: String, to: String)]
    private let lookup: [String: Rule]
    private let regex: NSRegularExpression?

    public init(rules: [Rule]) {
        entries = rules.map { ($0.from, $0.to) }
        var lookup: [String: Rule] = [:]
        for rule in rules {
            let key = Self.key(rule.from)
            if !key.isEmpty, lookup[key] == nil { lookup[key] = rule }
        }
        self.lookup = lookup
        let alternatives = lookup.keys.sorted { $0.count > $1.count }.map { key in
            key.split(separator: " ").map { NSRegularExpression.escapedPattern(for: String($0)).replacingOccurrences(of: "е", with: "[её]") }
                .joined(separator: "\\s+")
        }
        regex = alternatives.isEmpty ? nil : try? NSRegularExpression(
            pattern: "(?<![\\p{L}\\p{N}])(?:\(alternatives.joined(separator: "|")))(?![\\p{L}\\p{N}])",
            options: [.caseInsensitive])
    }

    public init(_ entries: [(from: String, to: String)]) {
        self.init(rules: entries.map { Rule(from: $0.from, to: $0.to) })
    }

    public init(_ dictionary: [String: String]) {
        self.init(dictionary.map { (from: $0.key, to: $0.value) })
    }

    /// Parses lines "from → to", "from -> to" or "from = to" ("#" starts a comment line).
    public init(text: String) {
        self.init(Self.parse(text))
    }

    /// The pairs of `text` (see `init(text:)`).
    public static func parse(_ text: String) -> [(from: String, to: String)] {
        var entries: [(from: String, to: String)] = []
        for line in text.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, !trimmed.hasPrefix("#") else { continue }
            for separator in ["→", "->", "="] {
                let parts = trimmed.components(separatedBy: separator)
                if parts.count == 2 {
                    entries.append((parts[0].trimmingCharacters(in: .whitespaces), parts[1].trimmingCharacters(in: .whitespaces)))
                    break
                }
            }
        }
        return entries
    }

    public var isEmpty: Bool { lookup.isEmpty }

    public func apply(_ text: String) -> String {
        guard let regex else { return text }
        var result = text
        for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).reversed() {
            guard let range = Range(match.range, in: result) else { continue }
            let matched = String(result[range])
            guard let rule = lookup[Self.key(matched)] else { continue }
            if rule.after != nil || !rule.notAfter.isEmpty, !rule.applies(after: Self.word(before: range.lowerBound, in: result)) {
                continue
            }
            var replacement = rule.to
            if Self.isCapitalized(matched), !replacement.prefix(while: { !$0.isWhitespace }).contains(where: \.isUppercase) {
                replacement = replacement.prefix(1).uppercased() + replacement.dropFirst()
            }
            result.replaceSubrange(range, with: replacement)
        }
        return result
    }

    /// Starts with a capital that is not part of an all-caps word («Ютуб», «Я»; not «NPM»).
    static func isCapitalized(_ text: String) -> Bool {
        let word = text.prefix { !$0.isWhitespace }
        guard let first = word.first, first.isUppercase else { return false }
        return word.count == 1 || word.dropFirst().contains(where: \.isLowercase)
    }

    /// The word that ends right before `index`, separated from it by whitespace only ("" if none).
    static func word(before index: String.Index, in text: String) -> String {
        var end = index
        while end > text.startIndex, text[text.index(before: end)].isWhitespace { end = text.index(before: end) }
        guard end < index else { return "" }
        var start = end
        while start > text.startIndex, text[text.index(before: start)].isLetter { start = text.index(before: start) }
        return String(text[start..<end])
    }

    /// How keys match: lowercased, ё = е, single spaces.
    public static func key(_ text: String) -> String {
        text.lowercased().replacingOccurrences(of: "ё", with: "е").split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}
