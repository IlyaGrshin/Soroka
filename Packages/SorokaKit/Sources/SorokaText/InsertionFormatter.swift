/// Adapts recognized text to the context left of the cursor: leading space, sentence capitalization, and the user's
/// `TextStyle` (punctuation, capital letters).
public enum InsertionFormatter {
    public static func format(_ text: String, precedingText: String?, style: TextStyle = .standard) -> String {
        guard !text.isEmpty else { return text }
        var body = text
        let last = precedingText?.last
        if let preceding = precedingText, let last {
            let sentenceEnded = ".!?\n".contains(last) || preceding.trimmingCharacters(in: .whitespaces).last.map { ".!?".contains($0) } ?? true
            let firstWord = TextStyle.core(body.prefix { !$0.isWhitespace }).lowercased()
            if !sentenceEnded, let first = body.first, first.isUppercase, !isLikelyProperNoun(body), !style.keepCase.contains(firstWord) {
                body = first.lowercased() + body.dropFirst()
            }
        }
        if !style.isStandard {
            body = style.apply(body)
            guard !body.isEmpty else { return "" }
        }
        guard let last else { return body }
        let needsSpace = !last.isWhitespace && !"([{«\"'/".contains(last) && !(body.first.map { ",.!?;:)]}»".contains($0) } ?? false)
        return needsSpace ? " " + body : body
    }

    /// Heuristic: keep capitalization for acronyms ("API", "ООО").
    static func isLikelyProperNoun(_ text: String) -> Bool {
        let firstWord = text.prefix { !$0.isWhitespace && !$0.isPunctuation }
        return firstWord.count > 1 && firstWord.allSatisfy(\.isUppercase)
    }
}

import Foundation
