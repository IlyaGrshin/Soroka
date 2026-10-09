import Foundation

/// Finds dictated text in a field and the user's later edits to it (developer data capture: the edited text is the
/// reference transcript). Works on UTF-16 offsets, the unit of Accessibility ranges.
public enum InsertionReadback {
    public enum Outcome: Sendable, Equatable {
        /// The dictated region was left as inserted.
        case unchanged(String)
        /// Every edit since the insertion lies inside the dictated region: its new text.
        case corrected(String)
        /// Edits cross the region's borders (or the field changed otherwise): no reliable reference.
        case unknown
    }

    /// The span of `after` (field text right after the last insertion) that differs from `before` (at Fn down).
    public static func insertedRange(before: String, after: String) -> Range<Int>? {
        let a = Array(before.utf16), b = Array(after.utf16)
        let (p, s) = commonEnds(a, b)
        let range = p..<(b.count - s)
        return range.isEmpty ? nil : range
    }

    /// Text of `range` in `text` (UTF-16 offsets).
    public static func text(_ text: String, _ range: Range<Int>) -> String {
        let u = Array(text.utf16)
        guard range.lowerBound >= 0, range.upperBound <= u.count else { return "" }
        return String(decoding: u[range], as: UTF16.self)
    }

    /// Compares the field later on with the text right after insertion.
    public static func reference(after: String, region: Range<Int>, later: String) -> Outcome {
        let a = Array(after.utf16), b = Array(later.utf16)
        guard region.upperBound <= a.count, !region.isEmpty else { return .unknown }
        let dictated = String(decoding: a[region], as: UTF16.self)
        if a == b { return .unchanged(dictated) }
        let (p, s) = commonEnds(a, b)
        let changeEnd = a.count - s
        // Typing continued right after the last dictated word without a space: that word was changed.
        if p == region.upperBound, p < b.count, isWordUnit(b[p]), isWordUnit(a[region.upperBound - 1]) { return .unknown }
        // Typing right before the first dictated word without a space.
        if changeEnd == region.lowerBound, region.lowerBound > 0, b.count - s > 0, isWordUnit(b[b.count - s - 1]),
           isWordUnit(a[region.lowerBound]) { return .unknown }
        // Edits only outside the region (e.g. the user typed on after it).
        if changeEnd <= region.lowerBound || p >= region.upperBound { return .unchanged(dictated) }
        if p >= region.lowerBound, changeEnd <= region.upperBound {
            let end = b.count - (a.count - region.upperBound)
            guard end >= region.lowerBound else { return .unknown }
            return .corrected(String(decoding: b[region.lowerBound..<end], as: UTF16.self))
        }
        return .unknown
    }

    // MARK: - Anchored region (vocabulary learning)

    /// Context kept on each side of the dictated region to find it again later.
    public static let contextLength = 48
    /// Shortest context that is searched for anywhere in the later text; a shorter one (the region is next to the
    /// field's start) must stay at the field's start.
    public static let minAnchor = 8
    /// Extra words of the later text considered after the dictated ones when the region's end has no anchor.
    static let slackWords = CorrectionDiff.maxWords * CorrectionDiff.maxEdits

    /// The dictated text and the text right around it (right after insertion), found again later by that context
    /// even when the field changed elsewhere: the user typed on, the terminal printed output, the scrollback moved.
    public struct Anchored: Sendable, Equatable {
        public var dictated: String
        /// Up to `contextLength` UTF-16 units right before the region (empty: the region starts the field).
        public var left: String
        /// Up to `contextLength` UTF-16 units right after the region (empty: the region ends the field).
        public var right: String

        public init(dictated: String, left: String, right: String) {
            self.dictated = dictated
            self.left = left
            self.right = right
        }

        /// `region` of `after` (UTF-16 offsets) with its context.
        public init(after: String, region: Range<Int>, context: Int = InsertionReadback.contextLength) {
            let u = Array(after.utf16)
            let lower = min(max(0, region.lowerBound), u.count), upper = min(max(lower, region.upperBound), u.count)
            var leftStart = max(0, lower - context)
            if leftStart > 0, leftStart < lower, UTF16.isTrailSurrogate(u[leftStart]) { leftStart += 1 }
            var rightEnd = min(u.count, upper + context)
            if rightEnd < u.count, rightEnd > upper, UTF16.isLeadSurrogate(u[rightEnd - 1]) { rightEnd -= 1 }
            dictated = String(decoding: u[lower..<upper], as: UTF16.self)
            left = String(decoding: u[leftStart..<lower], as: UTF16.self)
            right = String(decoding: u[upper..<rightEnd], as: UTF16.self)
        }
    }

    /// The dictated region in `later` compared with what was inserted: `.unknown` when it can't be found
    /// unambiguously.
    public static func locate(_ anchored: Anchored, in later: String) -> Outcome {
        guard let range = find(anchored, in: later) else { return .unknown }
        let text = Self.text(later, range)
        return text == anchored.dictated ? .unchanged(text) : .corrected(text)
    }

    /// Where the dictated region is in `later` (UTF-16 offsets), by its left context (the longest still-present
    /// suffix of it, at least `minAnchor` long) and either its right context (the longest present prefix) or, when
    /// that is gone or too short to trust (the region ended the field and text was appended: typing on, terminal
    /// output), by aligning the dictated words with the words that follow, within the line if the dictation had
    /// no line break. nil when nothing is found or the candidates disagree.
    public static func find(_ anchored: Anchored, in later: String) -> Range<Int>? {
        let hay = later as NSString
        let dictatedLength = (anchored.dictated as NSString).length
        guard dictatedLength > 0, let lefts = leftEnds(anchored.left, in: hay) else { return nil }
        let maxSpan = dictatedLength * 2 + 64
        var found: [Range<Int>] = []
        if let rights = rightStarts(anchored.right, in: hay) {
            for l in lefts {
                for r in rights where r >= l && r - l <= maxSpan { found.append(l..<r) }
            }
        }
        if found.isEmpty {
            found = lefts.compactMap { l in openEnd(anchored.dictated, from: l, in: hay, maxSpan: maxSpan).map { l..<$0 } }
        }
        guard let first = found.first else { return nil }
        // Repeated context (the same text twice): fine only if every candidate reads the same.
        let text = hay.substring(with: NSRange(location: first.lowerBound, length: first.count))
        for range in found.dropFirst() where hay.substring(with: NSRange(location: range.lowerBound, length: range.count)) != text {
            return nil
        }
        return first
    }

    /// Anchor lengths to try, longest first.
    private static func anchorLengths(_ count: Int) -> [Int] {
        var out = [count]
        for n in [32, 16, minAnchor] where n < count { out.append(n) }
        return out
    }

    /// Offsets in `hay` right after the left context (nil: not found).
    static func leftEnds(_ left: String, in hay: NSString) -> [Int]? {
        let u = Array(left.utf16)
        if u.isEmpty { return [0] }
        if u.count < minAnchor { return hay.hasPrefix(left) ? [u.count] : nil }
        for n in anchorLengths(u.count) {
            var start = u.count - n
            if start > 0, UTF16.isTrailSurrogate(u[start]) { start += 1 }
            let needle = String(decoding: u[start...], as: UTF16.self)
            let hits = occurrences(of: needle, in: hay)
            if !hits.isEmpty { return hits.map { $0 + (u.count - start) } }
        }
        return nil
    }

    /// Offsets in `hay` where the right context starts (nil: too short to trust, or not found).
    static func rightStarts(_ right: String, in hay: NSString) -> [Int]? {
        let u = Array(right.utf16)
        guard u.count >= minAnchor else { return nil }
        for n in anchorLengths(u.count) {
            var end = n
            if end < u.count, UTF16.isLeadSurrogate(u[end - 1]) { end -= 1 }
            let hits = occurrences(of: String(decoding: u[..<end], as: UTF16.self), in: hay)
            if !hits.isEmpty { return hits }
        }
        return nil
    }

    /// Up to 16 offsets of `needle` in `hay` (UTF-16, literal); more mean the anchor says nothing.
    private static func occurrences(of needle: String, in hay: NSString) -> [Int] {
        var out: [Int] = []
        var from = 0
        while from < hay.length, out.count <= 16 {
            let hit = hay.range(of: needle, options: .literal, range: NSRange(location: from, length: hay.length - from))
            if hit.location == NSNotFound { break }
            out.append(hit.location)
            from = hit.location + 1
        }
        return out.count > 16 ? [] : out
    }

    /// End of the region that starts at `start` when its right context is gone: the dictated words aligned with
    /// the words that follow (same word count for a changed tail, appended words left out). nil if no word matches.
    static func openEnd(_ dictated: String, from start: Int, in hay: NSString, maxSpan: Int) -> Int? {
        var limit = min(hay.length, start + maxSpan)
        if !dictated.contains(where: \.isNewline) {
            let newline = hay.rangeOfCharacter(from: .newlines, options: [], range: NSRange(location: start, length: limit - start))
            if newline.location != NSNotFound { limit = newline.location }
        }
        let wanted = words(dictated)
        var following = words(hay.substring(with: NSRange(location: start, length: limit - start)))
        if following.count > wanted.count + slackWords { following.removeLast(following.count - wanted.count - slackWords) }
        guard !wanted.isEmpty, !following.isEmpty else { return nil }
        let hunks = CorrectionDiff.hunks(wanted.map(\.key), following.map(\.key))
        // Nothing matched: no evidence this is the dictated text.
        if hunks.count == 1, hunks[0].a == 0..<wanted.count, hunks[0].b == 0..<following.count { return nil }
        let endWord: Int
        if let last = hunks.last, last.a.upperBound == wanted.count {
            endWord = min(following.count, last.b.lowerBound + last.a.count)
        } else {
            let shift = hunks.last.map { $0.b.upperBound - $0.a.upperBound } ?? 0
            endWord = wanted.count + shift
        }
        guard endWord > 0 else { return nil }
        return start + following[endWord - 1].end
    }

    /// Whitespace-separated words: comparison key (without punctuation around it) and end offset (UTF-16, after
    /// the punctuation).
    static func words(_ text: String) -> [(key: String, end: Int)] {
        var out: [(key: String, end: Int)] = []
        var current = "", offset = 0
        func close() {
            guard !current.isEmpty else { return }
            let core = String(current.drop { !$0.isLetter && !$0.isNumber }.reversed().drop { !$0.isLetter && !$0.isNumber }.reversed())
            out.append((core.isEmpty ? current : core, offset))
            current = ""
        }
        for ch in text {
            if ch.isWhitespace { close() } else { current.append(ch) }
            offset += ch.utf16.count
        }
        close()
        return out
    }

    /// Lengths of the common prefix and the common suffix (not overlapping the prefix).
    static func commonEnds(_ a: [UInt16], _ b: [UInt16]) -> (prefix: Int, suffix: Int) {
        var p = 0
        while p < a.count, p < b.count, a[p] == b[p] { p += 1 }
        var s = 0
        while s < a.count - p, s < b.count - p, a[a.count - 1 - s] == b[b.count - 1 - s] { s += 1 }
        return (p, s)
    }

    private static func isWordUnit(_ u: UInt16) -> Bool {
        guard let scalar = Unicode.Scalar(u) else { return true } // surrogate halves: part of a word
        return CharacterSet.alphanumerics.contains(scalar)
    }
}
