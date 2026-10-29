import AppKit
import QuartzCore
import SorokaInput
import SwiftUI

/// The overlay's content: a glowing caret that morphs into a text bubble and back.
///
/// The shape is an `OverlayOutline` (a rounded rect, or with `flowColumn` lines that flow like the text they are typed
/// into, merged once under each other); its path, glow and the rotating color field are Core Animation layers animated with
/// `CASpringAnimation`s, so all
/// continuous motion (the gradient's rotation, the glow's breathing, the springs) runs in the render server: the app
/// does no per-frame work, and nothing runs at all once the view is hidden. The one exception is a `flowColumn`
/// bubble's lines (`FlowLines`): each springs on its own and a display link rebuilds the outline from them while they
/// move, so a new line grows out of its corner and two pieces melt where they meet. Words are SwiftUI (short
/// transitions only). Coordinates are top-left based (`isFlipped`), shared by the layers (geometry-flipped root) and SwiftUI.
@MainActor
final class CaretOverlayView: NSView {
    enum Phase: Equatable { case hidden, caret, bubble }

    let text = OverlayTextModel()
    let metrics: OverlayLayout.Metrics
    /// The bubble's body mixed with what is behind it (onboarding's sky); nil: the window's color, for any app.
    private let bubbleTint: NSColor?
    /// Area the bubble must stay inside (the screen's visible frame, in this view's coordinates).
    var allowedArea: CGRect = .null
    /// The text column the caret is in (its left and right edge, view coordinates), when the caller knows it: the
    /// words flow like the field's own text, the first line from the caret to the column's edge, the next ones from
    /// its start, and the bubble's outline follows them. nil: a block bubble at the caret.
    var flowColumn: ClosedRange<CGFloat>?
    /// The field's line pitch (line height plus spacing) for `flowColumn`; nil: the bubble's own (twice its padding
    /// between lines).
    var flowLinePitch: CGFloat?
    private(set) var phase: Phase = .hidden
    /// Amber instead of blue: the bubble shows a problem (`CaretOverlay.warn`), not dictated text. Switches at once.
    var warning = false {
        didSet {
            guard warning != oldValue else { return }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            for field in [glowField, rimField] { field.colors = warning ? GlowPalette.warningConicColors : GlowPalette.conicColors }
            CATransaction.commit()
            text.warning = warning
        }
    }
    /// Insertion point in view coordinates (zero width).
    private(set) var caret: CGRect = .zero
    private var textSize: CGSize = .zero
    /// While true the bubble stays a caret even if the text block still has (exiting) words in it.
    private var collapsed = true
    /// Below the caret's line for this phrase (`OverlayLayout.placement`, decided when the bubble opens).
    private var dropped = false
    private var reduceMotion: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

    private let shapeView = LayerHostView()
    private var hosting: NSHostingView<OverlayTextView>!

    // Layer tree (inside shapeView's flipped root):
    //   glowHost  (mask: glowMask = shape + blurred shadow) ⊃ glowField (rotating conic gradient)  → soft halo
    //   fill      (shape, translucent body; the halo tints it from below)
    //   rimClip   (mask: rimClipMask = the shape) ⊃ rimHost (mask: rimMask, the outline stroked at twice the rim's
    //             width, so its inner half shows: even on every corner; the whole caret) ⊃ rimField (rotating conic).
    //             rimMask holds two strokes: the outline's two pieces, or for flowing lines the outline and the form
    //             it is turning from (two pieces melting into one staircase, or coming apart), cross-fading.
    private let glowHost = CALayer()
    private let glowMask = CAShapeLayer()
    private let glowField = CAGradientLayer()
    private let fill = CAShapeLayer()
    private let rimClip = CALayer()
    private let rimClipMask = CAShapeLayer()
    private let rimHost = CALayer()
    private let rimMask = CALayer()
    private let rimFirst = CAShapeLayer()
    private let rimSecond = CAShapeLayer()
    private let rimField = CAGradientLayer()
    /// `flowColumn`: the bubble's lines, sprung one by one; the outline is built from them on each display frame
    /// while they move (`drawLines`).
    private var flowLines = FlowLines()
    private var linesMode = false
    /// Whether the drawn lines are one staircase; when that changes the rim cross-fades until `rimFadeEnd`.
    private var linesMerged: Bool?
    private var rimFadeEnd: CFTimeInterval = 0
    private var displayLink: CADisplayLink?
    /// Clips the words to the shape (a clip-path): they open and close with the bubble and never show outside it.
    private let textMask = CAShapeLayer()
    private var fields: [CALayer] { [glowField, rimField] }
    /// The outline and rim width last applied (model values; `rebase` shifts them).
    private var currentShape = OverlayOutline(rect: .zero, radius: 0)
    private var currentRim: CGFloat = 0

    override var isFlipped: Bool { true }

    override convenience init(frame: NSRect) {
        self.init(frame: frame, metrics: OverlayLayout.Metrics(), bubbleTint: nil)
    }

    init(frame: NSRect, metrics: OverlayLayout.Metrics, bubbleTint: NSColor?) {
        self.metrics = metrics
        self.bubbleTint = bubbleTint
        super.init(frame: frame)
        shapeView.frame = bounds
        shapeView.autoresizingMask = [.width, .height]
        addSubview(shapeView)
        buildLayers()

        hosting = NSHostingView(rootView: OverlayTextView(model: text) { [weak self] size in self?.textSizeChanged(size) })
        hosting.sizingOptions = []
        hosting.frame = bounds
        hosting.autoresizingMask = [.width, .height]
        addSubview(hosting)
        hosting.wantsLayer = true
        textMask.fillColor = CGColor(gray: 0, alpha: 1)
        textMask.frame = bounds
        hosting.layer?.mask = textMask
        updateColors()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window == nil { stopDisplayLink() }
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateColors()
    }

    // MARK: - Public API

    /// The real caret thickens and lights up at `caret` (view coordinates).
    func show(caret: CGRect, lineHeight: CGFloat) {
        self.caret = caret
        text.reduceMotion = reduceMotion
        text.fontSize = Self.fontSize(forCaretHeight: lineHeight)
        text.maxWidth = metrics.maxTextWidth
        text.firstIndent = 0
        text.fieldSpacing = flowColumn != nil
        text.lineSpacing = flowColumn == nil ? 2 : max(4, (flowLinePitch ?? text.lineHeight + 2 * metrics.paddingY) - text.lineHeight)
        text.exit = .revise
        var still = Transaction()
        still.disablesAnimations = true
        withTransaction(still) { _ = text.setText("") }
        textSize = .zero
        collapsed = true
        phase = .caret
        // Start as the thin system caret, then grow into the glowing one.
        apply(shape: thinCaret, style: .caret, alpha: 0, motion: nil)
        startAmbientAnimations()
        apply(shape: caretShape, style: .caret, alpha: 1, motion: .appear(reduceMotion))
        placeText(animated: false)
    }

    /// Shows the live (not yet inserted) text; the last `volatileCount` words are dimmed (may still change).
    /// Revised words cross-fade; new ones flow in.
    func setText(_ string: String, volatileCount: Int = 0, firstIndex: Int = 0) {
        guard phase != .hidden else { return }
        text.exit = .revise
        withAnimation(textAnimation) { _ = text.setText(string, volatileCount: volatileCount, firstIndex: firstIndex) }
        if string.isEmpty {
            collapsed = true
            relayout(motion: .collapse(reduceMotion))
        } else if collapsed {
            // Opens at the new text's measured size (not the previous phrase's, which would spring open an empty
            // blob first); the text's own size report right after refines it mid-spring.
            collapsed = false
            if let column = flowColumn {
                // Wrapped exactly like the field: the first line's text starts at the caret, a word with no room left
                // on it starts the next line (`WordFlow`), so nothing moves when the text goes in.
                dropped = false
                text.maxWidth = column.upperBound - column.lowerBound - 2 * metrics.paddingX
                text.firstIndent = max(0, caret.minX - (column.lowerBound + metrics.paddingX))
            } else {
                let placement = OverlayLayout.placement(caret: caret, bounds: layoutBounds, metrics: metrics)
                dropped = placement.dropped
                text.maxWidth = placement.maxTextWidth
                text.firstIndent = 0
            }
            textSize = estimatedSize(of: string)
            relayout(motion: .expand(reduceMotion))
        } else if flowColumn != nil {
            // Follows each word (a word on a later line can leave the block's size as it was), without the opening
            // stretch: words arrive faster than it settles, and overlapping bouncy springs make the outline wave.
            relayout(motion: .grow(reduceMotion))
        }
    }

    /// `string` laid out like the text block: the widest line up to `maxWidth`, wrapped lines below it.
    private func estimatedSize(of string: String) -> CGSize {
        let width = ceil((string as NSString).size(withAttributes: [.font: text.font]).width)
        let lines = max(1, ceil(width / text.maxWidth))
        return CGSize(width: min(width, text.maxWidth), height: lines * text.lineHeight + (lines - 1) * 2)
    }

    /// The text is being inserted into the field: words flow into the caret and the bubble collapses back to it.
    /// `caret`: where the caret will be once the text is in (its end), when the caller knows: the bubble collapses
    /// straight there and the words flow toward it, instead of back to the start and then over.
    func commit(toward caret: CGRect? = nil) {
        guard phase != .hidden else { return }
        collapsed = true
        text.exit = .commit
        if let caret {
            text.commitDirection = caret.minX >= self.caret.minX ? 1 : -1
            self.caret = caret
        } else {
            text.commitDirection = -1
        }
        relayout(motion: .collapse(reduceMotion))
        // Removal transitions are read from the previous render, so clear on the next turn (after `exit` applied).
        Task { @MainActor in
            withAnimation(textAnimation) { _ = text.setText("") }
        }
    }

    /// Live insertion: the first `count` shown words went into the field — they flow into the caret (the commit
    /// exit) while the rest (`remaining`, starting at word `firstIndex`) stays in the bubble with its identity.
    func pour(_ count: Int, remaining: String, volatileCount: Int, firstIndex: Int) {
        guard phase != .hidden, count > 0 else { return }
        text.exit = .commit
        // Removal transitions are read from the previous render: drop the words on the next turn.
        Task { @MainActor in
            guard self.phase != .hidden else { return }
            withAnimation(self.textAnimation) { _ = self.text.setText(remaining, volatileCount: volatileCount, firstIndex: firstIndex) }
            if remaining.isEmpty {
                self.collapsed = true
                self.relayout(motion: .collapse(self.reduceMotion))
            }
        }
    }

    /// The caret moved (text was inserted, the field scrolled, the window moved).
    func moveCaret(to caret: CGRect) {
        guard phase != .hidden, caret != self.caret else { return }
        self.caret = caret
        relayout(motion: .move(reduceMotion))
    }

    /// Shifts everything by `delta` without animation (the window was moved by `-delta` to keep the overlay on screen).
    func rebase(by delta: CGVector) {
        flowLines.offset(dx: delta.dx, dy: delta.dy)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for field in fields {
            let current = (field.presentation() ?? field).position
            field.removeAnimation(forKey: "position")
            field.position = CGPoint(x: current.x + delta.dx, y: current.y + delta.dy)
        }
        // The outline lands where it was heading (a spring in flight ends early: rare, the panel only moves for a
        // caret leaving it).
        let shape = currentShape.offsetBy(dx: delta.dx, dy: delta.dy)
        for layer in [glowMask, fill, rimFirst, rimSecond, rimClipMask, textMask] {
            layer.removeAnimation(forKey: "path")
            layer.removeAnimation(forKey: "shadowPath")
        }
        if linesMode {
            drawLines(at: CACurrentMediaTime())
        } else {
            setPaths(shape, rim: currentRim)
        }
        CATransaction.commit()
        if let column = flowColumn { flowColumn = (column.lowerBound + delta.dx)...(column.upperBound + delta.dx) }
        caret = caret.offsetBy(dx: delta.dx, dy: delta.dy)
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) { text.origin = CGPoint(x: text.origin.x + delta.dx, y: text.origin.y + delta.dy) }
    }

    /// Thin back down and fade out; `completion` runs when nothing is visible.
    func hide(completion: @escaping @MainActor () -> Void) {
        guard phase != .hidden else { completion(); return }
        phase = .hidden
        collapsed = true
        text.exit = .revise
        withAnimation(.easeOut(duration: 0.15)) { _ = text.setText("") }
        let thin = thinCaret
        CATransaction.begin()
        CATransaction.setCompletionBlock { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { return }
                if self.phase == .hidden { self.stopAmbientAnimations() }
                completion()
            }
        }
        apply(shape: thin, style: .caret, alpha: 0, motion: .disappear(reduceMotion))
        CATransaction.commit()
    }

    // MARK: - Layout

    private func textSizeChanged(_ size: CGSize) {
        textSize = size
        // With `flowColumn` the outline comes from the measured lines, already applied by `setText`.
        if !collapsed, flowColumn == nil { relayout(motion: .expand(reduceMotion)) }
    }

    private func relayout(motion: Motion) {
        guard phase != .hidden else { return }
        if collapsed || textSize.width < 1 {
            phase = .caret
            apply(shape: caretShape, style: .caret, alpha: 1, motion: motion)
        } else {
            phase = .bubble
            if flowColumn != nil {
                applyLines(flowLineRects(), motion: motion)
            } else {
                apply(shape: block(bubbleFrame(for: textSize)), style: .bubble, alpha: 1, motion: motion)
            }
        }
        placeText(animated: true)
    }

    private var caretShape: OverlayOutline { block(OverlayLayout.caretShape(caret: caret, metrics: metrics)) }

    private var thinCaret: OverlayOutline {
        block(CGRect(x: caret.minX - 0.75, y: caret.minY, width: 1.5, height: max(caret.height, metrics.minCaretHeight)))
    }

    /// A rounded rect with the caret's or bubble's corner rule.
    private func block(_ rect: CGRect) -> OverlayOutline {
        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
        let aligned = CaretGeometry.pixelAligned(rect, scale: scale)
        return OverlayOutline(rect: aligned, radius: OverlayLayout.cornerRadius(for: aligned, lineHeight: text.lineHeight, metrics: metrics))
    }

    /// `flowColumn`: the rect around each line of the words, as they wrap like the field's text, keyed by the line's
    /// index in the flow. An empty first line (no room for a word after the caret) has none: the bubble starts on the
    /// next one.
    private func flowLineRects() -> [(index: Int, rect: CGRect)] {
        let origin = textOrigin(for: textSize)
        let height = text.lineHeight
        // Every line gets half the space between lines above and below it: lines meet halfway, so the outline is one
        // piece, and a line standing out of its neighbour keeps its text centered.
        let pad = (x: metrics.paddingX, y: text.lineSpacing / 2)
        return text.lines().enumerated().compactMap { index, line in
            guard line.maxX > line.minX else { return nil }
            return (index, CGRect(x: origin.x + line.minX - pad.x, y: origin.y + line.y - pad.y,
                                  width: line.maxX - line.minX + 2 * pad.x, height: height + 2 * pad.y))
        }
    }

    /// Corner radius of a multi-line `flowColumn` outline, and of one line (a pill).
    private var lineRadii: (radius: CGFloat, line: CGFloat) {
        let line = (text.lineHeight + text.lineSpacing) / 2
        return (min(metrics.multilineRadius, line), line)
    }

    private var layoutBounds: CGRect { allowedArea.isNull ? bounds : allowedArea.intersection(bounds) }

    private func bubbleFrame(for content: CGSize) -> CGRect {
        OverlayLayout.bubble(caret: caret, content: content, firstLineHeight: text.lineHeight, bounds: layoutBounds,
                             metrics: metrics, dropped: dropped)
    }

    /// Text block origin: the bubble's content corner (also while collapsed, so new words appear where it opens).
    /// Moves only when the caret moves or the bubble is pushed off a screen edge.
    private func placeText(animated: Bool) {
        let origin = textOrigin(for: textSize)
        guard origin != text.origin else { return }
        if animated, !reduceMotion {
            withAnimation(.spring(duration: Motion.moveDuration, bounce: Motion.moveBounce)) { text.origin = origin }
        } else {
            text.origin = origin
        }
    }

    /// The text block's top-left: the bubble's content corner, or with `flowColumn` the column's start (the first
    /// line indented to the caret, `firstIndent`) on the caret's line or, `dropped`, the next one.
    private func textOrigin(for size: CGSize) -> CGPoint {
        if let column = flowColumn {
            let y = dropped ? caret.maxY + metrics.lineGap + metrics.paddingY : caret.midY - text.lineHeight / 2
            return CGPoint(x: column.lowerBound + metrics.paddingX, y: y)
        }
        let bubble = bubbleFrame(for: size.width < 1 ? CGSize(width: 1, height: text.lineHeight) : size)
        return CGPoint(x: bubble.minX + metrics.paddingX, y: bubble.minY + metrics.paddingY)
    }

    private var textAnimation: Animation? { reduceMotion ? .easeOut(duration: 0.2) : .spring(duration: 0.42, bounce: 0.18) }

    static func fontSize(forCaretHeight height: CGFloat) -> CGFloat {
        min(max((height * 0.8).rounded(), 13), 22)
    }

    // MARK: - Layers

    private enum Style { case caret, bubble }

    enum Motion {
        /// `grow`: an open bubble following its words, no overshoot.
        case appear(Bool), expand(Bool), grow(Bool), move(Bool), collapse(Bool), disappear(Bool)
        static let moveDuration = 0.45
        static let moveBounce = 0.12

        /// (duration, bounce) of the spring, or nil for Reduce Motion's short cross-fade.
        var spring: (Double, Double)? {
            switch self {
            case .appear(let reduced): reduced ? nil : (0.35, 0.3)
            case .expand(let reduced): reduced ? nil : (0.5, 0.2) // the iPadOS-pointer stretch
            case .grow(let reduced): reduced ? nil : (0.3, 0)
            case .move(let reduced): reduced ? nil : (Self.moveDuration, Self.moveBounce)
            case .collapse(let reduced): reduced ? nil : (0.38, 0) // no overshoot below the caret's width
            case .disappear(let reduced): reduced ? nil : (0.28, 0)
            }
        }
    }

    private func buildLayers() {
        let root = shapeView.layer!
        root.isGeometryFlipped = true
        root.masksToBounds = false

        for field in [glowField, rimField] {
            field.type = .conic
            field.startPoint = CGPoint(x: 0.5, y: 0.5)
            field.endPoint = CGPoint(x: 0.5, y: 0)
            field.colors = GlowPalette.conicColors
            field.bounds = CGRect(x: 0, y: 0, width: 1000, height: 1000)
            // A light HDR lift for the glow (`GlowPalette.headroom`), modulated to sit with the rest of the screen.
            if #available(macOS 26, *) { field.preferredDynamicRange = .constrainedHigh }
        }
        glowMask.fillColor = CGColor(gray: 0, alpha: 1)
        glowMask.shadowColor = CGColor(gray: 0, alpha: 1)
        glowMask.shadowOpacity = 1
        glowMask.shadowOffset = .zero
        glowHost.mask = glowMask
        glowHost.addSublayer(glowField)

        for stroke in [rimFirst, rimSecond] {
            stroke.fillColor = nil
            stroke.strokeColor = CGColor(gray: 0, alpha: 1)
            stroke.frame = root.bounds
            rimMask.addSublayer(stroke)
        }
        rimHost.mask = rimMask
        rimHost.addSublayer(rimField)
        rimClipMask.fillColor = CGColor(gray: 0, alpha: 1)
        rimClip.mask = rimClipMask
        rimClip.addSublayer(rimHost)

        for host in [glowHost, rimClip, rimHost, fill] {
            host.frame = root.bounds
            host.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
        }
        // Masks are not sublayers: sized to their host by hand.
        for mask in [glowMask, rimMask, rimClipMask] { mask.frame = root.bounds }
        root.addSublayer(glowHost)
        root.addSublayer(fill)
        root.addSublayer(rimClip)
        root.opacity = 1
        glowHost.opacity = 0
        fill.opacity = 0
        rimHost.opacity = 0
    }

    private func updateColors() {
        let dark = effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if let bubbleTint {
            fill.fillColor = bubbleTint.cgColor
            fill.strokeColor = CGColor(gray: 1, alpha: 0.14)
        } else {
            fill.fillColor = dark ? CGColor(gray: 0.09, alpha: 0.84) : CGColor(gray: 1, alpha: 0.86)
            fill.strokeColor = dark ? CGColor(gray: 1, alpha: 0.08) : CGColor(gray: 0, alpha: 0.06)
        }
        fill.lineWidth = 0.5
        CATransaction.commit()
        // Light mode: the blues need a strong halo to read as bright on white.
        glowStrength = dark ? 0.85 : 0.8
    }

    private var glowStrength: Float = 0.85

    /// The outline morphs corner to corner into `target`: the caret, a block bubble, a flowing bubble opening or
    /// collapsing (from the outline its lines drew last).
    private func apply(shape target: OverlayOutline, style: Style, alpha: Float, motion: Motion?) {
        if linesMode { leaveLines() }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let path = target.path()
        for layer in [glowMask, fill, textMask, rimClipMask] { animate(layer, "path", path, motion) }
        animate(glowMask, "shadowPath", path, motion)
        animate(rimFirst, "path", target.first.path(), motion)
        animate(rimSecond, "path", target.second.path(), motion)
        currentShape = target
        applyStyle(bounds: target.bounds, style: style, alpha: alpha, motion: motion)
        CATransaction.commit()
    }

    /// The glow, body and rim of the caret or the bubble (everything but the outline's path).
    private func applyStyle(bounds: CGRect, style: Style, alpha: Float, motion: Motion?) {
        let center = CGPoint(x: bounds.midX, y: bounds.midY)
        let bubble = style == .bubble
        // The caret is the rim at half its width (a solid bar), so a closing bubble condenses into it as an outline
        // instead of flashing a big gradient slab; the bubble keeps a hairline.
        let rim = bubble ? CGFloat(1.5) : metrics.caretWidth / 2 + 0.25
        for stroke in [rimFirst, rimSecond] { animate(stroke, "lineWidth", 2 * rim, motion) }
        currentRim = rim
        for field in fields { animate(field, "position", NSValue(point: center), motion) }
        animate(glowMask, "shadowRadius", CGFloat(bubble ? 14 : 6), motion)
        animate(glowHost, "opacity", alpha * (bubble ? glowStrength * 0.8 : glowStrength), motion, fade: true)
        animate(fill, "opacity", bubble ? alpha : Float(0), motion, fade: true)
        animate(rimHost, "opacity", alpha, motion, fade: true)
    }

    /// Model paths without animation (`rebase`, merging).
    private func setPaths(_ shape: OverlayOutline, rim: CGFloat) {
        let path = shape.path()
        for layer in [glowMask, fill, textMask, rimClipMask] {
            layer.removeAnimation(forKey: "path")
            layer.path = path
        }
        glowMask.removeAnimation(forKey: "shadowPath")
        glowMask.shadowPath = path
        for (stroke, piece) in [(rimFirst, shape.first), (rimSecond, shape.second)] {
            stroke.removeAnimation(forKey: "path")
            stroke.path = piece.path()
            stroke.lineWidth = 2 * rim
        }
        currentShape = shape
    }

    /// Sets the model value and, unless `motion` is nil, animates from the on-screen (presentation) value — so an
    /// interrupted spring continues from where it visibly is.
    private func animate(_ layer: CALayer, _ keyPath: String, _ value: Any, _ motion: Motion?, fade: Bool = false) {
        // Mid-animation the screen shows the presentation value; otherwise the model value is what is (or is about
        // to be) on screen — presentation() would still hold the last committed frame, e.g. a previous session's.
        let model = layer.value(forKeyPath: keyPath)
        let from = layer.animation(forKey: keyPath) != nil ? (layer.presentation()?.value(forKeyPath: keyPath) ?? model) : model
        layer.setValue(value, forKeyPath: keyPath)
        guard let motion, let from else {
            layer.removeAnimation(forKey: keyPath)
            return
        }
        let animation: CABasicAnimation
        if let (duration, bounce) = motion.spring {
            if fade {
                // Opacity/colors: no overshoot, just follow the spring's timing.
                animation = CABasicAnimation()
                animation.duration = duration * 0.7
                animation.timingFunction = CAMediaTimingFunction(name: .easeOut)
            } else {
                let spring = CASpringAnimation(perceptualDuration: duration, bounce: bounce)
                spring.duration = spring.settlingDuration
                animation = spring
            }
        } else {
            animation = CABasicAnimation()
            animation.duration = 0.2
            animation.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        }
        animation.keyPath = keyPath
        animation.fromValue = from
        animation.toValue = value
        layer.add(animation, forKey: keyPath)
    }

    /// The color field's rotation and the halo's breathing: render-server loops, started on show, removed on hide.
    private func startAmbientAnimations() {
        guard !reduceMotion else {
            stopAmbientAnimations()
            return
        }
        for field in fields where field.animation(forKey: "spin") == nil {
            let spin = CABasicAnimation(keyPath: "transform.rotation.z")
            spin.fromValue = 0
            spin.toValue = CGFloat.pi * 2
            spin.duration = 5
            spin.repeatCount = .infinity
            field.add(spin, forKey: "spin")
        }
        if glowField.animation(forKey: "breathe") == nil {
            let breathe = CABasicAnimation(keyPath: "opacity")
            breathe.fromValue = 1
            breathe.toValue = 0.6
            breathe.duration = 1.2
            breathe.autoreverses = true
            breathe.repeatCount = .infinity
            breathe.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            glowField.add(breathe, forKey: "breathe")
        }
    }

    private func stopAmbientAnimations() {
        for field in fields {
            field.removeAnimation(forKey: "spin")
            field.removeAnimation(forKey: "breathe")
        }
    }
}

// MARK: - Flowing lines

extension CaretOverlayView {
    /// `flowColumn` bubble: each line springs to its rect (a new one out of its top-left corner, the first out of the
    /// caret) and `drawLines` builds the outline from where they are on every display frame until they settle.
    private func applyLines(_ lines: [(index: Int, rect: CGRect)], motion: Motion) {
        let now = CACurrentMediaTime()
        let opening = !linesMode
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if opening {
            linesMode = true
            flowLines.removeAll()
            linesMerged = nil
            rimFadeEnd = 0
            // The paths are set frame by frame from here on.
            for layer in [glowMask, fill, textMask, rimClipMask, rimFirst, rimSecond] { layer.removeAnimation(forKey: "path") }
            glowMask.removeAnimation(forKey: "shadowPath")
            for stroke in [rimFirst, rimSecond] { stroke.removeAnimation(forKey: "opacity") }
            rimFirst.opacity = 1
            rimSecond.opacity = 0
        }
        let spring = motion.spring.map { OverlaySpring(duration: $0.0, bounce: $0.1) }
        flowLines.set(lines, spring: spring, at: now, opening: opening ? caretShape.first.top : nil)
        let bounds = lines.dropFirst().reduce(lines.first?.rect ?? caretShape.bounds) { $0.union($1.rect) }
        applyStyle(bounds: bounds, style: .bubble, alpha: 1, motion: motion)
        drawLines(at: now)
        CATransaction.commit()
        startDisplayLink()
    }

    /// The outline from the lines where they are at `now`; while two pieces melt into one staircase (or come apart)
    /// also the form it is turning from, the rim cross-fading between them and the body their union.
    private func drawLines(at now: CFTimeInterval) {
        let rects = flowLines.rects(at: now)
        guard !rects.isEmpty else { return }
        let radii = lineRadii
        let natural = OverlayOutline(lines: rects, radius: radii.radius, lineRadius: radii.line)
        let merged = rects.count > 1 && natural.merged
        if let was = linesMerged, was != merged { startRimFade(at: now) }
        linesMerged = merged
        let previous = now < rimFadeEnd ? OverlayOutline(lines: rects, radius: radii.radius, lineRadius: radii.line, merged: !merged) : nil
        let outline = natural.path()
        let union = CGMutablePath()
        union.addPath(outline)
        if let previous { union.addPath(previous.path()) }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for layer in [glowMask, fill, textMask, rimClipMask] { layer.path = union }
        glowMask.shadowPath = union
        rimFirst.path = outline
        rimSecond.path = previous?.path()
        CATransaction.commit()
        currentShape = natural
    }

    /// The lines became one staircase or two pieces: the new outline's rim fades in where they meet as the old one's
    /// fades out. A fade still running the other way continues from where it is (the outlines swap layers).
    private func startRimFade(at now: CFTimeInterval) {
        let shown = rimFirst.presentation()?.opacity ?? rimFirst.opacity
        let going = now < rimFadeEnd ? (rimSecond.presentation()?.opacity ?? rimSecond.opacity) : 0
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for stroke in [rimFirst, rimSecond] { stroke.removeAnimation(forKey: "opacity") }
        rimFirst.opacity = going
        rimSecond.opacity = shown
        let fade = Motion.grow(reduceMotion)
        animate(rimFirst, "opacity", Float(1), fade, fade: true)
        animate(rimSecond, "opacity", Float(0), fade, fade: true)
        CATransaction.commit()
        rimFadeEnd = now + (fade.spring.map { $0.0 * 0.7 } ?? 0.2)
    }

    /// Back to morphing whole outlines: the outline drawn last, one piece per stroke again, is where it starts from.
    private func leaveLines() {
        drawLines(at: CACurrentMediaTime())
        stopDisplayLink()
        linesMode = false
        flowLines.removeAll()
        linesMerged = nil
        rimFadeEnd = 0
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for stroke in [rimFirst, rimSecond] {
            stroke.removeAnimation(forKey: "opacity")
            stroke.opacity = 1
        }
        setPaths(currentShape, rim: currentRim)
        CATransaction.commit()
    }

    private func startDisplayLink() {
        guard displayLink == nil else { return }
        let link = displayLink(target: self, selector: #selector(stepLines(_:)))
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    private func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    @objc private func stepLines(_ link: CADisplayLink) {
        let now = CACurrentMediaTime()
        drawLines(at: now)
        // Settled: the paths stay as they are, nothing runs per frame until the lines move again.
        if !flowLines.isAnimating(at: now), now >= rimFadeEnd { stopDisplayLink() }
    }

}

/// Layer-hosting view: we own its layer tree, AppKit never reorders or resizes our sublayers behind our back.
private final class LayerHostView: NSView {
    override init(frame: NSRect) {
        super.init(frame: frame)
        layer = CALayer()
        wantsLayer = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override var isFlipped: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}
