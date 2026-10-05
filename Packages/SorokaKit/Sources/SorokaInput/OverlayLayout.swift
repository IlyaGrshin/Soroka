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

        public init() {}
    }

    /// Thick caret centered on the insertion point.
    public static func caretShape(caret: CGRect, metrics: Metrics = Metrics()) -> CGRect {
        let height = max(caret.height, metrics.minCaretHeight)
        return CGRect(x: caret.minX - metrics.caretWidth / 2, y: caret.midY - height / 2,
                      width: metrics.caretWidth, height: height)
    }

    /// Bubble holding `content` (laid-out text size): text starts exactly at the caret's x (the words sit where
    /// they will be inserted), the first line is centered on the caret's line, and it grows right and down.
    /// Shifted left / up to stay inside `bounds` (the screen's visible frame).
    public static func bubble(caret: CGRect, content: CGSize, firstLineHeight: CGFloat, bounds: CGRect,
                              metrics: Metrics = Metrics()) -> CGRect {
        let width = ceil(content.width) + 2 * metrics.paddingX
        let height = ceil(content.height) + 2 * metrics.paddingY
        var x = caret.minX - metrics.paddingX
        var y = caret.midY - firstLineHeight / 2 - metrics.paddingY
        if !bounds.isNull, bounds.width > 0, bounds.height > 0 {
            x = min(x, bounds.maxX - metrics.edgeMargin - width)
            x = max(x, bounds.minX + metrics.edgeMargin)
            y = min(y, bounds.maxY - metrics.edgeMargin - height)
            y = max(y, bounds.minY + metrics.edgeMargin)
        }
        return CGRect(x: x, y: y, width: width, height: height)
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
