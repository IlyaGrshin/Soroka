/// Adapts recognized text to the context left of the cursor: leading space, sentence capitalization.
public enum InsertionFormatter {
    public static func format(_ text: String, precedingText: String?) -> String {
        guard !text.isEmpty else { return text }
        guard let preceding = precedingText, let last = preceding.last else { return text }
        var body = text
        let sentenceEnded = ".!?\n".contains(last) || preceding.trimmingCharacters(in: .whitespaces).last.map { ".!?".contains($0) } ?? true
        if !sentenceEnded, let first = body.first, first.isUppercase, !isLikelyProperNoun(body) {
            body = first.lowercased() + body.dropFirst()
        }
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
