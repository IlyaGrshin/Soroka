import Foundation

/// User replacements applied to recognized text: "ютуб" → "YouTube", "джира" → "Jira", "соль ка" → "Solka".
/// Keys match whole words (one or several, any whitespace between them), case-insensitively and with ё = е; the longest
/// key wins where keys overlap. A replacement that starts lowercase is capitalized when the matched text was
/// (sentence start). Complements decoder-side biasing (`GigaAMRNNTEngine.setBiasPhrases`), which can only make the
/// model prefer spellings it can produce.
public struct ReplacementMap: Sendable {
    public let entries: [(from: String, to: String)]
    private let lookup: [String: String]
    private let regex: NSRegularExpression?

    public init(_ entries: [(from: String, to: String)]) {
        let cleaned = entries.map { (Self.key($0.from), $0.to) }.filter { !$0.0.isEmpty }
        self.entries = entries
        var lookup: [String: String] = [:]
        for (key, value) in cleaned where lookup[key] == nil { lookup[key] = value }
        self.lookup = lookup
        let alternatives = lookup.keys.sorted { $0.count > $1.count }.map { key in
            key.split(separator: " ").map { NSRegularExpression.escapedPattern(for: String($0)).replacingOccurrences(of: "е", with: "[её]") }
                .joined(separator: "\\s+")
        }
        regex = alternatives.isEmpty ? nil : try? NSRegularExpression(
            pattern: "(?<![\\p{L}\\p{N}])(?:\(alternatives.joined(separator: "|")))(?![\\p{L}\\p{N}])",
            options: [.caseInsensitive])
    }

    public init(_ dictionary: [String: String]) {
        self.init(dictionary.map { (from: $0.key, to: $0.value) })
    }

    /// Parses lines "from → to", "from -> to" or "from = to" ("#" starts a comment line).
    public init(text: String) {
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
        self.init(entries)
    }

    public var isEmpty: Bool { lookup.isEmpty }

    public func apply(_ text: String) -> String {
        guard let regex else { return text }
        var result = text
        for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).reversed() {
            guard let range = Range(match.range, in: result) else { continue }
            let matched = String(result[range])
            guard var replacement = lookup[Self.key(matched)] else { continue }
            if let first = matched.first, first.isUppercase, let r = replacement.first, r.isLowercase {
                replacement = r.uppercased() + replacement.dropFirst()
            }
            result.replaceSubrange(range, with: replacement)
        }
        return result
    }

    /// How keys match: lowercased, ё = е, single spaces.
    public static func key(_ text: String) -> String {
        text.lowercased().replacingOccurrences(of: "ё", with: "е").split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}
