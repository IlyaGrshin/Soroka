import CoreGraphics

/// Pure layout of the caret overlay (the glowing caret that morphs into a text bubble). Top-left-origin coordinates
/// of whatever space the caller uses (the overlay view), y growing down.
public enum OverlayLayout {
    public struct Metrics: Sendable, Equatable {
        /// Text inset inside the bubble.
        public var paddingX: CGFloat = 10
        public var paddingY: CGFloat = 6
        /// Widest text line before wrapping.
        public var maxTextWidth: CGFloat = 420
        /// The "thick caret" the real caret turns into while listening.
        public var caretWidth: CGFloat = 3.5
        public var minCaretHeight: CGFloat = 12
        /// Distance kept from the screen edges.
        public var edgeMargin: CGFloat = 8
        /// Bubbles taller than one line get this corner radius; one-liners are pills.
        public var multilineRadius: CGFloat = 14
        /// Space between the caret's line and a bubble dropped below it (no room to its right).
        public var lineGap: CGFloat = 4
        /// A dropped bubble starts at the area's leading edge, like a new line of a text column (onboarding); false:
        /// it stays as close to the caret as fits (a screen edge, where the leading edge is far from the caret).
        public var dropsToLeadingEdge = false
        /// Less room than this right of the caret: the bubble opens below the line (`placement`).
        public var minInlineWidth: CGFloat = 160

        public init() {}
    }

    /// Thick caret centered on the insertion point.
    public static func caretShape(caret: CGRect, metrics: Metrics = Metrics()) -> CGRect {
        let height = max(caret.height, metrics.minCaretHeight)
        return CGRect(x: caret.minX - metrics.caretWidth / 2, y: caret.midY - height / 2,
                      width: metrics.caretWidth, height: height)
    }

    /// Bubble holding `content` (laid-out text size): its left edge is the glowing caret's (it opens out of the caret
    /// and never covers the text before the insertion point), the first line is centered on the caret's line, and it
    /// grows right and down. With no room right of the caret it drops below the caret's line (sliding left on the line
    /// would cover the text just written); shifted left / up to stay inside `bounds` (the screen's visible frame).
    /// `dropped`: decided once when the bubble opens (`placement`), so it never jumps between the line and below it
    /// mid-phrase; nil decides by `content` (the bubble's current size).
    public static func bubble(caret: CGRect, content: CGSize, firstLineHeight: CGFloat, bounds: CGRect,
                              metrics: Metrics = Metrics(), dropped: Bool? = nil) -> CGRect {
        let width = ceil(content.width) + 2 * metrics.paddingX
        let height = ceil(content.height) + 2 * metrics.paddingY
        var x = caret.minX - metrics.caretWidth / 2
        var y = caret.midY - firstLineHeight / 2 - metrics.paddingY
        if !bounds.isNull, bounds.width > 0, bounds.height > 0 {
            let room = bounds.maxX - metrics.edgeMargin - width
            if dropped ?? (x > room) {
                x = metrics.dropsToLeadingEdge ? bounds.minX + metrics.edgeMargin : min(x, room)
                y = caret.maxY + metrics.lineGap
            }
            x = min(x, room)
            x = max(x, bounds.minX + metrics.edgeMargin)
            y = min(y, bounds.maxY - metrics.edgeMargin - height)
            y = max(y, bounds.minY + metrics.edgeMargin)
        }
        return CGRect(x: x, y: y, width: width, height: height)
    }

    /// Where a bubble opening at `caret` goes for the whole phrase: on the caret's line with its text wrapped to the
    /// room right of the caret, or below the line (less than `minInlineWidth` of room) at the full `maxTextWidth`.
    public static func placement(caret: CGRect, bounds: CGRect, metrics: Metrics = Metrics()) -> (dropped: Bool, maxTextWidth: CGFloat) {
        guard !bounds.isNull, bounds.width > 0 else { return (false, metrics.maxTextWidth) }
        let room = bounds.maxX - metrics.edgeMargin - (caret.minX - metrics.caretWidth / 2) - 2 * metrics.paddingX
        return room >= metrics.minInlineWidth ? (false, min(metrics.maxTextWidth, room)) : (true, metrics.maxTextWidth)
    }

    /// Capsule for the caret and one-line bubbles, a rounded rect for multi-line ones. Always > 0 and ≤ half the
    /// short side, so Core Animation interpolates between any two shapes without artifacts.
    public static func cornerRadius(for shape: CGRect, lineHeight: CGFloat, metrics: Metrics = Metrics()) -> CGFloat {
        let half = max(0.5, min(shape.width, shape.height) / 2)
        let singleLine = shape.height <= lineHeight + 2 * metrics.paddingY + 1
        return singleLine ? half : min(half, metrics.multilineRadius)
    }

    /// True when `inner` (plus `margin` for the glow) no longer fits in `container` — the overlay window must move.
    public static func needsReanchor(_ inner: CGRect, in container: CGRect, margin: CGFloat) -> Bool {
        !container.contains(inner.insetBy(dx: -margin, dy: -margin))
    }
}

/// The overlay's outline: one rounded rect (the caret, a one-line or block bubble), or text that flows like the field
/// it is typed into, a «staircase» of the first line (from the caret), the full lines between and the last line, its
/// steps joined with concave fillets as two shapes of liquid glass merge. Always 12 corners (blocks may be empty), so
/// a path animation morphs between any two outlines, one line growing into two included.
public struct OverlayShape: Equatable, Sendable {
    /// The first line; `middle` starts at its bottom and `bottom` at the middle's (empty ones have zero height).
    public var top: CGRect
    public var middle: CGRect
    public var bottom: CGRect
    public var radius: CGFloat

    public init(top: CGRect, middle: CGRect, bottom: CGRect, radius: CGFloat) {
        self.top = top
        self.middle = middle
        self.bottom = bottom
        self.radius = radius
    }

    /// A single rounded rect: the blocks below are a point at its bottom-left corner, the same form a line of text
    /// has, so any outline morphs into any other corner to corner (a second line flows out of that corner).
    public init(rect: CGRect, radius: CGFloat) {
        let corner = CGRect(x: rect.minX, y: rect.maxY, width: 0, height: 0)
        self.init(top: rect, middle: corner, bottom: corner, radius: radius)
    }

    /// Lines of text, top to bottom, each a rect around its words (contiguous: each starts where the previous ends);
    /// the blocks must overlap horizontally (`OverlayOutline` keeps lines that don't as two shapes). Edges of
    /// neighbouring lines closer than `radius` snap to the outer one (no hairline steps, as Telegram does).
    /// `lineRadius`: a single line's corners.
    public init(lines input: [CGRect], radius: CGFloat, lineRadius: CGFloat) {
        let lines = Self.snapped(input, within: radius)
        guard let first = lines.first else { self.init(rect: .zero, radius: radius); return }
        guard lines.count > 1, let last = lines.last else {
            self.init(rect: first, radius: lineRadius)
            return
        }
        let between = lines.dropFirst().dropLast()
        let middle = between.isEmpty
            ? CGRect(x: last.minX, y: first.maxY, width: last.width, height: 0)
            : between.reduce(between.first!) { $0.union($1) }
        self.init(top: first, middle: middle, bottom: last, radius: radius)
    }

    public var bounds: CGRect { top.union(middle).union(bottom) }

    /// Neighbouring lines whose left or right edges differ by less than `threshold` share the outer of the two.
    static func snapped(_ lines: [CGRect], within threshold: CGFloat) -> [CGRect] {
        var lines = lines
        var changed = true
        var passes = 0
        while changed, passes < lines.count * lines.count {
            changed = false
            passes += 1
            for i in lines.indices.dropLast() {
                let (a, b) = (lines[i], lines[i + 1])
                if a.maxX != b.maxX, abs(a.maxX - b.maxX) < threshold {
                    let right = max(a.maxX, b.maxX)
                    lines[i].size.width = right - a.minX
                    lines[i + 1].size.width = right - b.minX
                    changed = true
                }
                if a.minX != b.minX, abs(a.minX - b.minX) < threshold {
                    let left = min(a.minX, b.minX)
                    lines[i] = CGRect(x: left, y: a.minY, width: lines[i].maxX - left, height: a.height)
                    lines[i + 1] = CGRect(x: left, y: b.minY, width: lines[i + 1].maxX - left, height: b.height)
                    changed = true
                }
            }
        }
        return lines
    }

    public func offsetBy(dx: CGFloat, dy: CGFloat) -> Self {
        Self(top: top.offsetBy(dx: dx, dy: dy), middle: middle.offsetBy(dx: dx, dy: dy),
                     bottom: bottom.offsetBy(dx: dx, dy: dy), radius: radius)
    }

    /// Clockwise in top-left coordinates, from the first line's top-left corner.
    public var vertices: [CGPoint] {
        [CGPoint(x: top.minX, y: top.minY), CGPoint(x: top.maxX, y: top.minY), CGPoint(x: top.maxX, y: top.maxY),
         CGPoint(x: middle.maxX, y: middle.minY), CGPoint(x: middle.maxX, y: middle.maxY),
         CGPoint(x: bottom.maxX, y: bottom.minY), CGPoint(x: bottom.maxX, y: bottom.maxY),
         CGPoint(x: bottom.minX, y: bottom.maxY), CGPoint(x: bottom.minX, y: bottom.minY),
         CGPoint(x: middle.minX, y: middle.maxY), CGPoint(x: middle.minX, y: middle.minY),
         CGPoint(x: top.minX, y: top.maxY)]
    }

    /// The outline with every corner rounded, up to `radius` and half its shorter edge: both corners of a step between
    /// lines (convex and concave) round at half the step's width, as Telegram's multi-line backgrounds do
    /// (`LinkHighlightingNode`), so a small step is a small symmetric S and a wide one the full radius.
    /// Always one move, 12 lines and 12 curves: coincident vertices (empty blocks) round as one corner, the rest of
    /// their group as zero-radius curves.
    public func path() -> CGPath {
        let points = vertices
        let n = points.count
        func same(_ a: CGPoint, _ b: CGPoint) -> Bool { abs(a.x - b.x) < 0.01 && abs(a.y - b.y) < 0.01 }
        func distinct(from i: Int, step: Int) -> CGPoint? {
            var j = i
            for _ in 0..<n {
                j = (j + step + n) % n
                if !same(points[j], points[i]) { return points[j] }
            }
            return nil
        }
        func unit(_ v: CGVector) -> CGVector {
            let length = (v.dx * v.dx + v.dy * v.dy).squareRoot()
            return length > 0 ? CGVector(dx: v.dx / length, dy: v.dy / length) : CGVector(dx: 1, dy: 0)
        }
        typealias Corner = (start: CGPoint, c1: CGPoint, c2: CGPoint, end: CGPoint)
        let k: CGFloat = 0.5523 // cubic approximation of a quarter circle
        var corners: [Corner] = (0..<n).map { i in
            let v = points[i]
            // The last of a coincident group carries the corner: it is the one that becomes the step's inner corner
            // when the group splits (a second line flowing out), so the rounding morphs in place instead of jumping.
            let rounds = !same(points[(i + 1) % n], v)
            guard rounds, let previous = distinct(from: i, step: -1), let next = distinct(from: i, step: 1) else {
                return (v, v, v, v)
            }
            let inLength = hypot(v.x - previous.x, v.y - previous.y)
            let outLength = hypot(next.x - v.x, next.y - v.y)
            let r = max(0, min(radius, inLength / 2, outLength / 2))
            let din = unit(CGVector(dx: v.x - previous.x, dy: v.y - previous.y))
            let dout = unit(CGVector(dx: next.x - v.x, dy: next.y - v.y))
            let start = CGPoint(x: v.x - din.dx * r, y: v.y - din.dy * r)
            let end = CGPoint(x: v.x + dout.dx * r, y: v.y + dout.dy * r)
            return (start, CGPoint(x: start.x + din.dx * r * k, y: start.y + din.dy * r * k),
                    CGPoint(x: end.x - dout.dx * r * k, y: end.y - dout.dy * r * k), end)
        }
        // The rest of a coincident group waits where its rounded corner starts: at the sharp vertex, the outline would
        // run out past the curve and back, a hairline stub in any stroke.
        for i in 0..<n where same(points[(i + 1) % n], points[i]) {
            var carrier = i
            for _ in 0..<n where same(points[(carrier + 1) % n], points[i]) { carrier = (carrier + 1) % n }
            let start = corners[carrier].start
            corners[i] = (start, start, start, start)
        }
        let path = CGMutablePath()
        path.move(to: corners[0].end)
        for i in 1...n {
            let corner = corners[i % n]
            path.addLine(to: corner.start)
            path.addCurve(to: corner.end, control1: corner.c1, control2: corner.c2)
        }
        path.closeSubpath()
        return path
    }
}

/// The overlay's whole outline: two `OverlayShape`s, so two pieces of text can be apart or merged like liquid glass.
/// Text that flows like its field is its first line (from the caret) and the lines below (from the column's start):
/// once they stand under each other (overlapping by two corner radii) they are one staircase, the second piece shrunk
/// to a point inside it; until then two shapes (a short line under the end of an indented one), not one with an empty
/// stretch joining them. Every outline has the same structure, so a path animation morphs between any two.
public struct OverlayOutline: Equatable, Sendable {
    public var first: OverlayShape
    public var second: OverlayShape
    /// The lines below the first one as their own shape (nil: a single line or rect); while `merged` it is part of
    /// `first`, kept for morphing between apart and merged.
    public var tail: OverlayShape?
    public var merged: Bool

    public init(first: OverlayShape, second: OverlayShape, tail: OverlayShape? = nil, merged: Bool = false) {
        self.first = first
        self.second = second
        self.tail = tail
        self.merged = merged
    }

    /// One rounded rect (the second piece a point at its center).
    public init(rect: CGRect, radius: CGFloat) {
        self.init(first: OverlayShape(rect: rect, radius: radius), second: Self.point(at: CGPoint(x: rect.midX, y: rect.midY)))
    }

    /// Lines of text, top to bottom (see the type's description). `lineRadius`: a one-line piece's corners.
    public init(lines input: [CGRect], radius: CGFloat, lineRadius: CGFloat) {
        let lines = OverlayShape.snapped(input, within: radius)
        guard let head = lines.first else { self.init(rect: .zero, radius: radius); return }
        guard lines.count > 1 else { self.init(rect: head, radius: lineRadius); return }
        let rest = Array(lines.dropFirst())
        let tail = OverlayShape(lines: rest, radius: radius, lineRadius: lineRadius)
        let center = CGPoint(x: tail.bounds.midX, y: tail.bounds.midY)
        let overlap = min(head.maxX, tail.bounds.maxX) - max(head.minX, tail.bounds.minX)
        if overlap >= 2 * radius {
            self.init(first: OverlayShape(lines: lines, radius: radius, lineRadius: lineRadius), second: Self.point(at: center),
                      tail: tail, merged: true)
        } else {
            self.init(first: OverlayShape(rect: head, radius: lineRadius), second: tail, tail: tail)
        }
    }

    public var bounds: CGRect {
        second.bounds.width > 0 || second.bounds.height > 0 ? first.bounds.union(second.bounds) : first.bounds
    }

    public func offsetBy(dx: CGFloat, dy: CGFloat) -> Self {
        Self(first: first.offsetBy(dx: dx, dy: dy), second: second.offsetBy(dx: dx, dy: dy),
             tail: tail?.offsetBy(dx: dx, dy: dy), merged: merged)
    }

    /// Merged, but with the tail still drawn as its own piece (under the staircase): the moment of merging, before the
    /// tail's own outline has faded.
    public var withTail: Self {
        guard let tail else { return self }
        return Self(first: first, second: tail, tail: tail, merged: merged)
    }

    /// Both pieces (filled with the nonzero rule: they may overlap).
    public func path() -> CGPath {
        let path = CGMutablePath()
        path.addPath(first.path())
        path.addPath(second.path())
        return path
    }

    private static func point(at p: CGPoint) -> OverlayShape { OverlayShape(rect: CGRect(origin: p, size: .zero), radius: 0) }
}
