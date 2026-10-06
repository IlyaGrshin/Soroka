import AppKit
import QuartzCore
import SorokaInput
import SwiftUI

/// The overlay's content: a glowing caret that morphs into a text bubble and back.
///
/// Shape, glow and the rotating color field are Core Animation layers animated with `CASpringAnimation`s, so all
/// continuous motion (the gradient's rotation, the glow's breathing, the springs) runs in the render server: the app
/// does no per-frame work, and nothing runs at all once the view is hidden. Words are SwiftUI (short transitions
/// only). Coordinates are top-left based (`isFlipped`), shared by the layers (geometry-flipped root) and SwiftUI.
@MainActor
final class CaretOverlayView: NSView {
    enum Phase: Equatable { case hidden, caret, bubble }

    let text = OverlayTextModel()
    let metrics = OverlayLayout.Metrics()
    /// Area the bubble must stay inside (the screen's visible frame, in this view's coordinates).
    var allowedArea: CGRect = .null
    private(set) var phase: Phase = .hidden
    /// Insertion point in view coordinates (zero width).
    private(set) var caret: CGRect = .zero
    private var textSize: CGSize = .zero
    /// While true the bubble stays a caret even if the text block still has (exiting) words in it.
    private var collapsed = true
    private var reduceMotion: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

    private let shapeView = LayerHostView()
    private var hosting: NSHostingView<OverlayTextView>!

    // Layer tree (inside shapeView's flipped root):
    //   glowHost  (mask: glowMask = shape + blurred shadow) ⊃ glowField (rotating conic gradient)  → soft halo
    //   fill      (shape, translucent body; the halo tints it from below)
    //   rimHost   (mask: rimMask = shape border, or the whole shape for the caret) ⊃ rimField (rotating conic)
    private let glowHost = CALayer()
    private let glowMask = CALayer()
    private let glowField = CAGradientLayer()
    private let fill = CALayer()
    private let rimHost = CALayer()
    private let rimMask = CALayer()
    private let rimField = CAGradientLayer()
    private var shapeLayers: [CALayer] { [glowMask, fill, rimMask] }
    private var fields: [CALayer] { [glowField, rimField] }

    override var isFlipped: Bool { true }

    override init(frame: NSRect) {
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
        updateColors()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateColors()
    }

    // MARK: - Public API

    /// The real caret thickens and lights up at `caret` (view coordinates).
    func show(caret: CGRect, lineHeight: CGFloat) {
        self.caret = caret
        updateColors() // Reduce Transparency / Increase Contrast may have changed since the last dictation
        text.reduceMotion = reduceMotion
        text.fontSize = Self.fontSize(forCaretHeight: lineHeight)
        text.maxWidth = metrics.maxTextWidth
        text.exit = .revise
        var still = Transaction()
        still.disablesAnimations = true
        withTransaction(still) { _ = text.setText("") }
        textSize = .zero
        collapsed = true
        phase = .caret
        // Start as the thin system caret, then grow into the glowing one.
        let thin = CGRect(x: caret.minX - 0.75, y: caret.minY, width: 1.5, height: max(caret.height, metrics.minCaretHeight))
        apply(shape: thin, style: .caret, alpha: 0, motion: nil)
        startAmbientAnimations()
        apply(shape: OverlayLayout.caretShape(caret: caret, metrics: metrics), style: .caret, alpha: 1, motion: .appear(reduceMotion))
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
            // Opens with the last known size; the text's size report right after refines it mid-spring.
            collapsed = false
            relayout(motion: .expand(reduceMotion))
        }
    }

    /// The text is being inserted into the field: words flow into the caret and the bubble collapses back to it.
    func commit() {
        guard phase != .hidden else { return }
        collapsed = true
        text.exit = .commit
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
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for layer in shapeLayers + fields {
            let current = (layer.presentation() ?? layer).position
            removeAnimations(layer, "position")
            layer.position = CGPoint(x: current.x + delta.dx, y: current.y + delta.dy)
        }
        CATransaction.commit()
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
        let thin = CGRect(x: caret.minX - 0.75, y: caret.minY, width: 1.5, height: max(caret.height, metrics.minCaretHeight))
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
        guard !collapsed else { return }
        // The first report opens the bubble (the stretch); later ones (every new word) resize the open bubble with a
        // short, bounce-free additive spring that keeps the motion already under way.
        relayout(motion: phase == .bubble ? .resize(reduceMotion) : .expand(reduceMotion))
    }

    private func relayout(motion: Motion) {
        guard phase != .hidden else { return }
        if collapsed || textSize.width < 1 {
            phase = .caret
            apply(shape: OverlayLayout.caretShape(caret: caret, metrics: metrics), style: .caret, alpha: 1, motion: motion)
        } else {
            phase = .bubble
            apply(shape: bubbleFrame(for: textSize), style: .bubble, alpha: 1, motion: motion)
        }
        placeText(animated: true)
    }

    private func bubbleFrame(for content: CGSize) -> CGRect {
        OverlayLayout.bubble(caret: caret, content: content, firstLineHeight: text.lineHeight,
                             bounds: allowedArea.isNull ? bounds : allowedArea.intersection(bounds), metrics: metrics)
    }

    /// Text block origin: the bubble's content corner (also while collapsed, so new words appear where it opens).
    /// Moves only when the caret moves or the bubble is pushed off a screen edge.
    private func placeText(animated: Bool) {
        let size = textSize.width < 1 ? CGSize(width: 1, height: text.lineHeight) : textSize
        let bubble = bubbleFrame(for: size)
        let origin = CGPoint(x: bubble.minX + metrics.paddingX, y: bubble.minY + metrics.paddingY)
        guard origin != text.origin else { return }
        if animated, !reduceMotion {
            withAnimation(.spring(duration: Motion.moveDuration, bounce: Motion.moveBounce)) { text.origin = origin }
        } else {
            text.origin = origin
        }
    }

    private var textAnimation: Animation? { reduceMotion ? .easeOut(duration: 0.2) : .spring(duration: 0.42, bounce: 0.18) }

    static func fontSize(forCaretHeight height: CGFloat) -> CGFloat {
        min(max((height * 0.8).rounded(), 13), 22)
    }

    // MARK: - Layers

    private enum Style { case caret, bubble }

    enum Motion {
        case appear(Bool), expand(Bool), resize(Bool), move(Bool), collapse(Bool), disappear(Bool)
        static let moveDuration = 0.45
        static let moveBounce = 0.12

        /// (duration, bounce) of the spring, or nil for Reduce Motion's short cross-fade.
        var spring: (Double, Double)? {
            switch self {
            case .appear(let reduced): reduced ? nil : (0.35, 0.3)
            case .expand(let reduced): reduced ? nil : (0.5, 0.2) // the iPadOS-pointer stretch
            case .resize(let reduced): reduced ? nil : (0.3, 0) // a new word: grow, no wobble
            case .move(let reduced): reduced ? nil : (Self.moveDuration, Self.moveBounce)
            case .collapse(let reduced): reduced ? nil : (0.38, 0) // no overshoot below the caret's width
            case .disappear(let reduced): reduced ? nil : (0.28, 0)
            }
        }

        /// Geometry springs that stack instead of replacing each other (`isAdditive`): a resize arriving mid-expand
        /// or mid-resize adds its own offset, so the bubble never restarts from zero velocity.
        var isAdditive: Bool {
            switch self {
            case .expand, .resize: true
            case .appear, .move, .collapse, .disappear: false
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
        }
        glowMask.backgroundColor = CGColor(gray: 0, alpha: 1)
        glowMask.shadowColor = CGColor(gray: 0, alpha: 1)
        glowMask.shadowOpacity = 1
        glowMask.shadowOffset = .zero
        glowHost.mask = glowMask
        glowHost.addSublayer(glowField)

        rimMask.borderColor = CGColor(gray: 0, alpha: 1)
        rimHost.mask = rimMask
        rimHost.addSublayer(rimField)

        for layer in [glowMask, fill, rimMask] {
            layer.cornerCurve = .continuous
        }
        for host in [glowHost, rimHost] {
            host.frame = root.bounds
            host.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
        }
        root.addSublayer(glowHost)
        root.addSublayer(fill)
        root.addSublayer(rimHost)
        root.opacity = 1
        glowHost.opacity = 0
        fill.opacity = 0
        rimHost.opacity = 0
    }

    private func updateColors() {
        let dark = effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        let workspace = NSWorkspace.shared
        // Reduce Transparency: an opaque body. Increase Contrast: a 1 pt separator-coloured border.
        let alpha: CGFloat = workspace.accessibilityDisplayShouldReduceTransparency ? 1 : dark ? 0.84 : 0.86
        let highContrast = workspace.accessibilityDisplayShouldIncreaseContrast
        var separator = CGColor(gray: dark ? 1 : 0, alpha: 0.5)
        effectiveAppearance.performAsCurrentDrawingAppearance { separator = NSColor.separatorColor.cgColor }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        fill.backgroundColor = dark ? CGColor(gray: 0.09, alpha: alpha) : CGColor(gray: 1, alpha: alpha)
        fill.borderColor = highContrast ? separator : dark ? CGColor(gray: 1, alpha: 0.08) : CGColor(gray: 0, alpha: 0.06)
        fill.borderWidth = highContrast ? 1 : 0.5
        CATransaction.commit()
        glowStrength = dark ? 0.85 : 0.6
    }

    private var glowStrength: Float = 0.85

    private func apply(shape: CGRect, style: Style, alpha: Float, motion: Motion?) {
        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
        let rect = CaretGeometry.pixelAligned(shape, scale: scale)
        let radius = OverlayLayout.cornerRadius(for: rect, lineHeight: text.lineHeight, metrics: metrics)
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let size = CGRect(origin: .zero, size: rect.size)
        let bubble = style == .bubble

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for layer in shapeLayers {
            animate(layer, "bounds", NSValue(rect: size), motion)
            animate(layer, "position", NSValue(point: center), motion)
            animate(layer, "cornerRadius", radius, motion)
        }
        for field in fields { animate(field, "position", NSValue(point: center), motion) }
        animate(glowMask, "shadowRadius", CGFloat(bubble ? 14 : 6), motion)
        animate(glowHost, "opacity", alpha * (bubble ? glowStrength * 0.8 : glowStrength), motion, fade: true)
        animate(fill, "opacity", bubble ? alpha : Float(0), motion, fade: true)
        animate(rimHost, "opacity", alpha, motion, fade: true)
        // The caret is solid color; the bubble keeps a hairline of it as its rim.
        // The caret is the rim at half its width (a solid bar), so a closing bubble condenses into it as an
        // outline instead of flashing a big gradient slab; the bubble keeps a hairline.
        animate(rimMask, "borderWidth", bubble ? CGFloat(1.5) : metrics.caretWidth / 2 + 0.25, motion, fade: true)
        CATransaction.commit()
    }

    /// Sets the model value and, unless `motion` is nil, animates from the on-screen (presentation) value — so an
    /// interrupted spring continues from where it visibly is. Additive motions (`Motion.isAdditive`) stack instead.
    private func animate(_ layer: CALayer, _ keyPath: String, _ value: Any, _ motion: Motion?, fade: Bool = false) {
        let keyed = layer.animation(forKey: keyPath) != nil
        let stacked = additiveKeys(layer, keyPath)
        // Mid-animation the screen shows the presentation value; otherwise the model value is what is (or is about
        // to be) on screen — presentation() would still hold the last committed frame, e.g. a previous session's.
        let model = layer.value(forKeyPath: keyPath)
        let from = keyed || !stacked.isEmpty ? (layer.presentation()?.value(forKeyPath: keyPath) ?? model) : model
        layer.setValue(value, forKeyPath: keyPath)
        guard let motion, let from else {
            removeAnimations(layer, keyPath)
            return
        }
        if !fade, motion.isAdditive, let (duration, bounce) = motion.spring,
           // Running additive springs keep adding their own offsets to the model value, so the new one starts from
           // the old model value; a keyed animation being replaced hands over what is on screen.
           let base = keyed ? from : model, let delta = Self.difference(base, value) {
            if keyed { removeAnimations(layer, keyPath) }
            let spring = CASpringAnimation(perceptualDuration: duration, bounce: bounce)
            spring.duration = spring.settlingDuration
            spring.keyPath = keyPath
            spring.isAdditive = true
            spring.fromValue = delta
            spring.toValue = Self.zero(like: delta)
            additiveSerial &+= 1
            layer.add(spring, forKey: "\(keyPath)\(Self.additiveTag)\(additiveSerial)")
            return
        }
        for key in stacked { layer.removeAnimation(forKey: key) }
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

    private static let additiveTag = "+additive"
    private var additiveSerial = 0

    private func additiveKeys(_ layer: CALayer, _ keyPath: String) -> [String] {
        (layer.animationKeys() ?? []).filter { $0.hasPrefix(keyPath + Self.additiveTag) }
    }

    /// Removes the keyed and the additive animations of `keyPath`.
    private func removeAnimations(_ layer: CALayer, _ keyPath: String) {
        layer.removeAnimation(forKey: keyPath)
        for key in additiveKeys(layer, keyPath) { layer.removeAnimation(forKey: key) }
    }

    /// `a − b` for the animated value types (rect sizes, points, numbers); nil for anything else.
    private static func difference(_ a: Any, _ b: Any) -> Any? {
        if let a = a as? NSNumber, let b = b as? NSNumber { return NSNumber(value: a.doubleValue - b.doubleValue) }
        guard let a = a as? NSValue, let b = b as? NSValue else { return nil }
        let rect = NSValue(rect: .zero).objCType, point = NSValue(point: .zero).objCType
        if strcmp(a.objCType, rect) == 0, strcmp(b.objCType, rect) == 0 {
            let (r, s) = (a.rectValue, b.rectValue)
            return NSValue(rect: CGRect(x: r.minX - s.minX, y: r.minY - s.minY, width: r.width - s.width, height: r.height - s.height))
        }
        if strcmp(a.objCType, point) == 0, strcmp(b.objCType, point) == 0 {
            return NSValue(point: CGPoint(x: a.pointValue.x - b.pointValue.x, y: a.pointValue.y - b.pointValue.y))
        }
        return nil
    }

    private static func zero(like value: Any) -> Any {
        if value is NSNumber { return NSNumber(value: 0) }
        if let value = value as? NSValue, strcmp(value.objCType, NSValue(point: .zero).objCType) == 0 { return NSValue(point: .zero) }
        return NSValue(rect: .zero)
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
