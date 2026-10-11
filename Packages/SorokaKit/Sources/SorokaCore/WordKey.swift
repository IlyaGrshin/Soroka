import Foundation

/// How words are compared across hypotheses, references and phrase lists.
public enum WordKey {
    /// Word without case and punctuation, letters and digits only («Здесь.» ≈ «здесь»); `foldYo` also reads ё as е.
    @inlinable
    public static func make<S: StringProtocol>(_ word: S, foldYo: Bool = false) -> String {
        (foldYo ? folded(word) : word.lowercased()).filter { $0.isLetter || $0.isNumber }
    }

    /// Lowercased, ё read as е.
    @inlinable
    public static func folded<S: StringProtocol>(_ text: S) -> String {
        text.lowercased().replacingOccurrences(of: "ё", with: "е")
    }
}
