import SorokaCore

/// Adapts recognized text to the context left of the cursor: leading space, sentence capitalization, and the user's
/// `TextStyle` (punctuation, capital letters).
public enum InsertionFormatter {
    public static func format(_ text: String, precedingText: String?, style: TextStyle = .standard) -> String {
        guard !text.isEmpty else { return text }
        var body = text
        let last = precedingText?.last
        if let preceding = precedingText, let last {
            let sentenceEnded = last == "\n" || preceding.trimmingCharacters(in: .whitespaces).last.map(TextSpacing.sentenceEnds.contains) ?? true
            // Vocabulary words, acronyms («API», «ООО») and English «I» keep their capital.
            if !sentenceEnded, let first = body.first, first.isUppercase, !style.keepsCase(body.prefix { !$0.isWhitespace }) {
                body = first.lowercased() + body.dropFirst()
            }
        }
        if !style.isStandard {
            body = style.apply(body)
            guard !body.isEmpty else { return "" }
        }
        guard let last else { return body }
        let needsSpace = !last.isWhitespace && !"([{«\"'/".contains(last) && !TextSpacing.isUnspaced(last)
            && !(body.first.map { TextSpacing.closing.contains($0) || TextSpacing.isUnspaced($0) } ?? false)
        return needsSpace ? " " + body : body
    }
}

import Foundation
