import Foundation

/// Picks likely names and terms from on-screen text (the field being edited) for recognition biasing:
/// capitalized Cyrillic words that do not start a sentence ("Мкртчян", "Сбербанк") and Cyrillic abbreviations
/// ("СБП"), most frequent first. Common words are left out on purpose: an unrelated bias list costs accuracy.
public enum ContextTerms {
    public static func extract(from text: String, limit: Int = 100) -> [String] {
        var counts: [String: Int] = [:]
        var order: [String] = []
        // Capitalized at a sentence start proves nothing, but counts toward a word also seen mid-sentence.
        var sentenceStartCounts: [String: Int] = [:]
        var sentenceStart = true
        var word = ""
        func flush(_ terminator: Character?) {
            defer {
                word = ""
                if let terminator, ".!?\n…".contains(terminator) { sentenceStart = true }
            }
            guard !word.isEmpty else { return }
            let wasSentenceStart = sentenceStart
            sentenceStart = false
            guard word.count >= 3, word.allSatisfy(isCyrillicOrHyphen), let first = word.first, first.isUppercase else { return }
            let isAbbreviation = word.count <= 6 && word.allSatisfy { $0.isUppercase || $0 == "-" }
            guard isAbbreviation || !wasSentenceStart else { sentenceStartCounts[word, default: 0] += 1; return }
            if counts[word] == nil { order.append(word) }
            counts[word, default: 0] += 1
        }
        for character in text {
            if character.isLetter || (character == "-" && !word.isEmpty) { word.append(character) } else { flush(character) }
        }
        flush(nil)
        for (word, count) in sentenceStartCounts where counts[word] != nil { counts[word]! += count }
        let ranked = order.enumerated().sorted { a, b in
            let (ca, cb) = (counts[a.element]!, counts[b.element]!)
            return ca != cb ? ca > cb : a.offset < b.offset
        }
        let hyphen = CharacterSet(charactersIn: "-")
        return ranked.prefix(limit).map { $0.element.trimmingCharacters(in: hyphen) }
    }

    private static func isCyrillicOrHyphen(_ c: Character) -> Bool {
        c == "-" || c.unicodeScalars.allSatisfy { (0x0400...0x04FF).contains($0.value) }
    }
}
