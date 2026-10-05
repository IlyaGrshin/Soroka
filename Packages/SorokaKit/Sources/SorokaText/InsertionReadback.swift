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
