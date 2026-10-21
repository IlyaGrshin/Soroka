import CoreGraphics

/// Pure geometry behind `CaretLocator`: validation of what apps report through Accessibility, conversion between
/// the Accessibility/Quartz global space (origin at the top-left of the primary display, y down) and the AppKit
/// global space (origin at the bottom-left of the primary display, y up), and the fallbacks' synthetic carets.
/// All values are in points; Retina scale never enters AX geometry.
public enum CaretGeometry {
    /// Tallest rect still accepted as a caret (a 72 pt line in a zoomed editor); taller ones are a whole element.
    public static let maxCaretHeight: CGFloat = 160
    /// Height used for synthetic carets (element frame, mouse) when nothing better is known.
    public static let defaultLineHeight: CGFloat = 18
    /// A "caret" this far outside the focused element's frame is garbage (stale cache, wrong coordinate space).
    public static let elementTolerance: CGFloat = 48

    /// Quartz/AX global rect → AppKit global rect. `primaryHeight` is the height of the display with the menu bar
    /// (`CGDisplayBounds(CGMainDisplayID())`, which is also `NSScreen.screens[0]`). Works for any arrangement of
    /// secondary displays, including ones above or left of the primary (negative coordinates).
    public static func appKitRect(fromQuartz rect: CGRect, primaryHeight: CGFloat) -> CGRect {
        CGRect(x: rect.minX, y: primaryHeight - rect.maxY, width: rect.width, height: rect.height)
    }

    /// Narrowest field frame trusted as the bubble's horizontal bounds (a narrower one is a button or a wrong element).
    public static let minFieldWidth: CGFloat = 120

    /// The focused field's frame as the area the bubble keeps to horizontally, or nil when it doesn't look like the
    /// field the caret is in: too narrow, or the caret outside it (Accessibility frames in Electron and browsers are
    /// often off). Any coordinate space, as long as both rects share it.
    public static func fieldBounds(frame: CGRect, caret: CGRect) -> CGRect? {
        guard frame.width >= minFieldWidth, frame.height >= caret.height / 2,
              caret.minX >= frame.minX - 2, caret.minX <= frame.maxX + 2,
              caret.midY >= frame.minY - caret.height, caret.midY <= frame.maxY + caret.height else { return nil }
        return frame
    }

    /// AppKit global rect → Quartz/AX global rect (the conversion is its own inverse).
    public static func quartzRect(fromAppKit rect: CGRect, primaryHeight: CGFloat) -> CGRect {
        appKitRect(fromQuartz: rect, primaryHeight: primaryHeight)
    }

    /// Validates a rect an app returned for a collapsed (zero-length) range and normalizes it to a caret:
    /// zero width, left edge = insertion point. Returns nil for empty, non-finite, absurdly tall rects, rects on
    /// no display, and rects far outside the focused element (when its frame is known). Quartz coordinates.
    public static func caret(fromQuartz rect: CGRect, displays: [CGRect], element: CGRect? = nil) -> CGRect? {
        guard rect.origin.x.isFinite, rect.origin.y.isFinite, rect.width.isFinite, rect.height.isFinite else { return nil }
        let rect = rect.standardized
        guard rect.height >= 2, rect.height <= maxCaretHeight else { return nil }
        // Some apps answer "nothing" with a zero rect at the origin.
        guard rect.origin != .zero || rect.width > 0 else { return nil }
        // A collapsed range is a bar. A wide answer is a whole line or field (VS Code's Monaco answers its hidden
        // textarea's frame): its x is not the insertion point.
        guard rect.width <= max(4, rect.height * 1.5) else { return nil }
        let caret = CGRect(x: rect.minX, y: rect.minY, width: 0, height: rect.height)
        let probe = CGPoint(x: caret.minX, y: caret.midY)
        guard displays.isEmpty || displays.contains(where: { $0.insetBy(dx: -1, dy: -1).contains(probe) }) else { return nil }
        if let element, element.width > 0, element.height > 0,
           !element.insetBy(dx: -elementTolerance, dy: -elementTolerance).contains(probe) {
            return nil
        }
        return caret
    }

    /// Two caret estimates describe the same spot: same line (vertical centers within half a line) and x within
    /// a few points (a kerned pair or italic overhang).
    public static func agree(_ a: CGRect, _ b: CGRect) -> Bool {
        abs(a.midY - b.midY) <= max(a.height, b.height) / 2 && abs(a.minX - b.minX) <= 4
    }

    /// Caret after a character whose bounds are known (zero-length ranges unsupported by the app).
    public static func caret(afterCharacter rect: CGRect) -> CGRect {
        CGRect(x: rect.maxX, y: rect.minY, width: 0, height: rect.height)
    }

    /// Caret before a character whose bounds are known.
    public static func caret(beforeCharacter rect: CGRect) -> CGRect {
        CGRect(x: rect.minX, y: rect.minY, width: 0, height: rect.height)
    }

    /// Synthetic caret at the leading edge of a focused element (Quartz). Single-line fields: vertically centered;
    /// tall elements (editors, text areas): on the first line. Nil for elements that cannot be a text field.
    public static func caret(atLeadingEdgeOf element: CGRect, inset: CGFloat = 6) -> CGRect? {
        let element = element.standardized
        guard element.width >= 4, element.height >= 4, element.origin.x.isFinite, element.origin.y.isFinite else { return nil }
        let height = min(defaultLineHeight, element.height)
        let x = element.minX + min(inset, element.width / 4)
        let y = element.height <= defaultLineHeight * 2.5
            ? element.midY - height / 2
            : element.minY + min(inset, element.height / 4)
        return CGRect(x: x, y: y, width: 0, height: height)
    }

    /// Synthetic caret at the mouse pointer (Quartz point: the hot spot), sitting just right of the arrow.
    public static func caret(atMouse point: CGPoint) -> CGRect {
        CGRect(x: point.x + 12, y: point.y, width: 0, height: defaultLineHeight)
    }

    /// Maps a caret offset in an editable's whole text (UTF-16, as AX counts) to (run index, offset inside the run),
    /// given its static-text runs in document order. Runs are located left to right in `text` (block breaks between
    /// them are not part of any run). A caret on a boundary belongs to the run it ends, so it stays on that line.
    /// Nil when the offset is in a gap (e.g. an empty paragraph) or the runs do not match the text.
    public static func textRun(containing offset: Int, in text: String, runs: [String]) -> (index: Int, offset: Int)? {
        let full = Array(text.utf16)
        var cursor = 0
        for (index, run) in runs.enumerated() {
            let needle = Array(run.utf16)
            guard !needle.isEmpty else { continue }
            guard let start = firstIndex(of: needle, in: full, from: cursor) else { return nil }
            let end = start + needle.count
            if offset >= start, offset <= end { return (index, offset - start) }
            if offset < start { return nil }
            cursor = end
        }
        return nil
    }

    private static func firstIndex(of needle: [UInt16], in haystack: [UInt16], from: Int) -> Int? {
        guard needle.count <= haystack.count else { return nil }
        var i = from
        while i + needle.count <= haystack.count {
            if haystack[i] == needle[0], Array(haystack[i..<(i + needle.count)]) == needle { return i }
            i += 1
        }
        return nil
    }

    /// Display under `point` (Quartz), else the nearest one — for clamping overlays near screen edges.
    public static func display(for point: CGPoint, in displays: [CGRect]) -> CGRect? {
        if let hit = displays.first(where: { $0.contains(point) }) { return hit }
        return displays.min { distance(point, $0) < distance(point, $1) }
    }

    /// Rounds a rect's edges to the device pixel grid (`scale` = backing scale factor, 2 on Retina).
    public static func pixelAligned(_ rect: CGRect, scale: CGFloat) -> CGRect {
        guard scale > 0 else { return rect }
        func snap(_ v: CGFloat) -> CGFloat { (v * scale).rounded() / scale }
        let minX = snap(rect.minX), minY = snap(rect.minY)
        return CGRect(x: minX, y: minY, width: snap(rect.maxX) - minX, height: snap(rect.maxY) - minY)
    }

    private static func distance(_ p: CGPoint, _ r: CGRect) -> CGFloat {
        let dx = max(r.minX - p.x, 0, p.x - r.maxX)
        let dy = max(r.minY - p.y, 0, p.y - r.maxY)
        return (dx * dx + dy * dy).squareRoot()
    }
}
