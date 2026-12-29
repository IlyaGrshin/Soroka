import SorokaCore

/// How dictated text is written (Settings → Диктовка): punctuation and sentence capitalization, applied by
/// `InsertionFormatter` to every piece of a segment, so live insertion and the final text agree.
///
/// - `punctuation` off: sentence punctuation (. , ! ? ; : … and stand-alone dashes) is dropped. A mark between two
///   letters or digits stays (3.5, 10:30, google.com, «кто-то»), as do a number's sign or leading point (-5, .5) and a
///   URL scheme (https://); apostrophes, quotes and brackets stay.
/// - `capitalization` off: each sentence starts with a lowercase letter (a casual chat style), and the dictation's last
///   sentence has no period (`dropsFinalPeriod`; while inserting, `FinalPeriodHold`).
/// - With punctuation off there are no sentences inside the text: their starts are lowercased too, and only the start
///   of the inserted text follows the field (capitalized after a sentence end or in an empty field).
///
/// `keepCase` words (the user's terms and replacement targets) and acronyms («API», «ООО», English «I») never change.
/// Both rules depend only on the text before a word and on the word itself, so a prefix of the words is styled
/// exactly like the same words inside the longer text (what live insertion relies on).
public struct TextStyle: Sendable, Equatable {
    public var punctuation: Bool
    public var capitalization: Bool
    /// Lowercased words whose case is kept.
    public var keepCase: Set<String>

    public static let standard = Self()

    public init(punctuation: Bool = true, capitalization: Bool = true, keepCase: some Sequence<String> = [String]()) {
        self.punctuation = punctuation
        self.capitalization = capitalization
        // Only words written with a capital are names: a lowercase term («деплой») may start a lowercase sentence.
        self.keepCase = Set(keepCase.flatMap { $0.split(whereSeparator: \.isWhitespace).map { Self.core($0) } }
            .filter { $0.contains(where: \.isUppercase) }.map { $0.lowercased() })
    }

    /// Text as recognized (both options on).
    public var isStandard: Bool { punctuation && capitalization }

    /// Chat style: no period after the last sentence of a dictation.
    public var dropsFinalPeriod: Bool { punctuation && !capitalization }

    /// `text` styled on its own, its start treated as a sentence start (e.g. the last dictation in the menu).
    public func apply(_ text: String) -> String {
        guard !isStandard else { return text }
        var body = lowercasingSentenceStarts(text, includingFirst: !capitalization)
        if !punctuation { body = Self.strippingPunctuation(body) }
        return body
    }

    /// A whole dictation's text (`apply`, then no final period in chat style); pieces inserted one by one go through
    /// `apply` and `FinalPeriodHold` instead.
    public func applyToWhole(_ text: String) -> String {
        var body = apply(text)
        if dropsFinalPeriod, FinalPeriodHold.endsWithPeriod(body) { body.removeLast() }
        return body
    }

    /// A word that keeps its case: a vocabulary word or an acronym.
    func keepsCase<S: StringProtocol>(_ word: S) -> Bool {
        let core = Self.core(word)
        guard !core.isEmpty else { return true }
        if keepCase.contains(core.lowercased()) { return true }
        let letters = core.filter(\.isLetter)
        if letters.count > 1, letters.allSatisfy(\.isUppercase) { return true }
        // English «I», «I'm», «I'll».
        return core == "I" || core.hasPrefix("I'") || core.hasPrefix("I’")
    }

    /// Lowercases the first letter of each sentence start inside `text` (after . ! ? … and a space; with punctuation off,
    /// those starts too) and, if `includingFirst`, of the text's first word.
    func lowercasingSentenceStarts(_ text: String, includingFirst: Bool) -> String {
        let lowerInside = !capitalization || !punctuation
        guard includingFirst || lowerInside else { return text }
        var out = ""
        out.reserveCapacity(text.utf8.count)
        var atStart = includingFirst
        var sawEnd = false
        var index = text.startIndex
        while index < text.endIndex {
            let ch = text[index]
            if ch.isWhitespace {
                if sawEnd, lowerInside { atStart = true }
                sawEnd = false
                out.append(ch)
                index = text.index(after: index)
                continue
            }
            // A word: up to the next whitespace.
            let end = text[index...].firstIndex(where: \.isWhitespace) ?? text.endIndex
            let word = text[index..<end]
            if atStart, !keepsCase(word), let first = word.firstIndex(where: \.isLetter), word[first].isUppercase {
                out += String(word[..<first]) + word[first].lowercased() + String(word[word.index(after: first)...])
            } else {
                out += word
            }
            atStart = false
            // A sentence end may be closed by a quote or bracket: «дела?»», «так.)».
            sawEnd = word.last { !"»”\"')]".contains($0) }.map { ".!?…".contains($0) } ?? false
            index = end
        }
        return out
    }

    /// Sentence punctuation removed; whitespace left behind collapsed.
    static func strippingPunctuation(_ text: String) -> String {
        let chars = Array(text)
        var out = ""
        out.reserveCapacity(chars.count)
        func isWord(_ i: Int) -> Bool { i >= 0 && i < chars.count && (chars[i].isLetter || chars[i].isNumber) }
        func isNumber(_ i: Int) -> Bool { i < chars.count && chars[i].isNumber }
        /// A mark that is part of a token: between two letters or digits, a sign or leading point of a number («-5»,
        /// «.5»), a URL scheme («https://»).
        func isPartOfToken(_ i: Int) -> Bool {
            if isWord(i - 1), isWord(i + 1) { return true }
            if chars[i] == "-" || chars[i] == "." { return !isWord(i - 1) && isNumber(i + 1) }
            return chars[i] == ":" && isWord(i - 1) && i + 1 < chars.count && chars[i + 1] == "/"
        }
        for (i, ch) in chars.enumerated() {
            if marks.contains(ch), TextSpacing.isUnspaced(ch) {
                // «你好，世界» → «你好 世界»: a space where the mark was, not at the start.
                if !out.isEmpty, out.last != " ", out.last != "\n" { out.append(" ") }
                continue
            }
            if marks.contains(ch), !isPartOfToken(i) { continue }
            // Spaces collapse; none before a line break or at the start of a line.
            if ch == " " || ch == "\t" {
                if out.isEmpty || out.last == " " || out.last == "\n" { continue }
                out.append(" ")
                continue
            }
            if ch.isNewline, out.last == " " { out.removeLast() }
            out.append(ch)
        }
        while out.last == " " { out.removeLast() }
        return out
    }

    /// Marks dropped with punctuation off (kept inside a token, see `strippingPunctuation`).
    static let marks: Set<Character> = TextSpacing.sentenceEnds.union(
        ["…", ",", ";", ":", "¡", "¿", "-", "–", "—", "、", "，", "；", "：", "،", "؛", "၊", "፣", "፤"])

    /// The word without the punctuation around it: «(Москва),» → «Москва».
    static func core<S: StringProtocol>(_ word: S) -> Substring {
        let s = Substring(word)
        guard let first = s.firstIndex(where: { $0.isLetter || $0.isNumber }),
              let last = s.lastIndex(where: { $0.isLetter || $0.isNumber }) else { return "" }
        return s[first...last]
    }
}
