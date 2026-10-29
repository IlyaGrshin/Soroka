import AppKit
import SwiftUI

/// Words shown inside the caret overlay's bubble. Driven by `CaretOverlayView`; positions are in its top-left space.
@MainActor @Observable
final class OverlayTextModel {
    struct Word: Identifiable, Equatable {
        /// Index + text: a revised word gets a new identity (cross-fades), unchanged words keep theirs.
        let id: String
        let text: String
        /// Stagger for words that arrived in the same update, so they flow in one by one.
        let delay: Double
        /// Still likely to change (the streaming partial's tail): drawn dimmed until it settles.
        var volatile = false
    }

    /// How removed words leave: a revision cross-fades in place, a commit flows into the caret.
    enum Exit { case revise, commit }

    private(set) var words: [Word] = []
    var exit: Exit = .revise
    /// Where committed words flow: -1 left (back into the caret at the bubble's start), 1 right (to the caret at the
    /// end of the inserted text, `CaretOverlayView.commit(toward:)`).
    var commitDirection: CGFloat = -1
    /// Top-left of the text block.
    var origin: CGPoint = .zero
    var maxWidth: CGFloat = 420
    /// Where the first line starts inside the block (text that flows like its field: the first line from the caret,
    /// the next ones from the column's edge); 0: a plain block.
    var firstIndent: CGFloat = 0
    var fontSize: CGFloat = 15
    var reduceMotion = false
    /// The words are a problem notice (`CaretOverlay.warn`): they arrive tinted amber.
    var warning = false

    var font: NSFont { .systemFont(ofSize: fontSize, weight: .medium) }
    var lineHeight: CGFloat { ceil(font.ascender - font.descender + font.leading) }
    /// Between words: a bubble's own airy spacing, or the font's real space when the words wrap like their field's.
    var wordSpacing: CGFloat {
        fieldSpacing ? (" " as NSString).size(withAttributes: [.font: font]).width : fontSize * 0.28
    }
    /// `wordSpacing` is the font's space (`CaretOverlayView.flowColumn`).
    var fieldSpacing = false
    /// Space between lines: 2 in a block bubble; with `flowColumn` the field's own line pitch minus a line, so the
    /// bubble's lines sit on the field's.
    var lineSpacing: CGFloat = 2

    /// The shown words' lines as `WordFlow` lays them out, measured with the font (the bubble's outline is drawn
    /// from them before SwiftUI reports): each line's start and end x and its top, in block coordinates.
    func lines() -> [(minX: CGFloat, maxX: CGFloat, y: CGFloat)] {
        // Unrounded, as the field lays them out: rounding each word up adds up and wraps a line a word early.
        let widths = words.map { ($0.text as NSString).size(withAttributes: [.font: font]).width }
        return WordFlow.lines(widths: widths, spacing: wordSpacing, maxWidth: maxWidth, firstIndent: firstIndent).enumerated().map {
            (minX: $1.minX, maxX: $1.maxX, y: CGFloat($0) * (lineHeight + lineSpacing))
        }
    }

    /// Replaces the shown text; the last `volatileCount` words are drawn dimmed. `firstIndex`: position of the first
    /// word in the dictation's word sequence (words before it are already in the field), so the words left after a
    /// live insertion keep their identity. Returns true if anything changed.
    @discardableResult
    func setText(_ text: String, volatileCount: Int = 0, firstIndex: Int = 0) -> Bool {
        let tokens = text.split(whereSeparator: \.isWhitespace).map(String.init)
        let firstVolatile = tokens.count - min(max(0, volatileCount), tokens.count)
        var fresh = 0
        let next = tokens.enumerated().map { index, token -> Word in
            let id = "\(firstIndex + index)\u{1F}\(token)"
            if var kept = words.first(where: { $0.id == id }) {
                kept.volatile = index >= firstVolatile
                return kept
            }
            defer { fresh += 1 }
            return Word(id: id, text: token, delay: reduceMotion ? 0 : Double(min(fresh, 6)) * 0.055,
                        volatile: index >= firstVolatile)
        }
        guard next != words else { return false }
        words = next
        return true
    }
}

/// The text block: wrapping word flow with per-word entrance/exit transitions. Reports its laid-out size so the
/// bubble (Core Animation, outside SwiftUI) can spring to it.
struct OverlayTextView: View {
    let model: OverlayTextModel
    let onSize: (CGSize) -> Void

    var body: some View {
        WordFlow(spacing: model.wordSpacing, lineSpacing: model.lineSpacing, maxWidth: model.maxWidth,
                 firstIndent: model.firstIndent) {
            ForEach(model.words) { word in
                WordView(text: word.text, volatile: word.volatile, warning: model.warning, reduceMotion: model.reduceMotion)
                    .transition(transition(for: word))
            }
        }
        .font(Font(model.font))
        .fixedSize()
        .onGeometryChange(for: CGSize.self) { $0.size } action: { onSize($0) }
        .offset(x: model.origin.x, y: model.origin.y)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        // Positions are the view's own (the shapes are layers): a window's title bar safe area, when the overlay sits
        // under it (onboarding's full-size content), must not push the words below the bubble.
        .ignoresSafeArea()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func transition(for word: OverlayTextModel.Word) -> AnyTransition {
        if model.reduceMotion {
            return AnyTransition.opacity.animation(.easeOut(duration: 0.2))
        }
        let insertion = AnyTransition.modifier(active: WordEffect(opacity: 0, x: 0, y: model.fontSize * 0.45, scale: 0.96, blur: 3),
                                               identity: WordEffect())
            .animation(.spring(duration: 0.42, bounce: 0.18).delay(word.delay))
        let removal: AnyTransition = switch model.exit {
        case .revise:
            AnyTransition.modifier(active: WordEffect(opacity: 0, x: 0, y: -model.fontSize * 0.3, scale: 1, blur: 2),
                                   identity: WordEffect())
                .animation(.easeOut(duration: 0.18))
        case .commit:
            AnyTransition.modifier(active: WordEffect(opacity: 0, x: model.commitDirection * model.fontSize * 0.9, y: 0, scale: 0.82, blur: 1.5),
                                   identity: WordEffect())
                .animation(.easeIn(duration: 0.22))
        }
        return .asymmetric(insertion: insertion, removal: removal)
    }
}

/// A word that arrives tinted with the glow palette and settles into the primary text color.
private struct WordView: View {
    let text: String
    let volatile: Bool
    let warning: Bool
    let reduceMotion: Bool
    @Environment(\.colorScheme) private var colorScheme
    @State private var settled = false

    var body: some View {
        Text(text)
            .foregroundStyle(settled ? AnyShapeStyle(volatile ? .secondary : .primary)
                                     : AnyShapeStyle(GlowPalette.textGradient(dark: colorScheme == .dark, warning: warning)))
            .animation(.easeOut(duration: reduceMotion ? 0.01 : 0.25), value: volatile)
            .onAppear {
                withAnimation(.easeOut(duration: reduceMotion ? 0.01 : 0.7).delay(reduceMotion ? 0 : 0.25)) { settled = true }
            }
    }
}

private struct WordEffect: ViewModifier {
    var opacity: Double = 1
    var x: CGFloat = 0
    var y: CGFloat = 0
    var scale: CGFloat = 1
    var blur: CGFloat = 0

    func body(content: Content) -> some View {
        content
            .scaleEffect(scale, anchor: .leading)
            .offset(x: x, y: y)
            .blur(radius: blur)
            .opacity(opacity)
    }
}

/// Left-to-right wrapping of words or chips. Wraps at `maxWidth`, or at the proposed width when it is nil. Reports the
/// width actually used (longest line), not the proposal, so a bubble hugs short text. An item wider than a line is
/// offered the line's width (a chip truncates, a word wraps).
struct WordFlow: Layout {
    var spacing: CGFloat
    var lineSpacing: CGFloat
    var maxWidth: CGFloat?
    /// The first line starts here; a first word that doesn't fit after it starts the next line (as the field wraps
    /// it), leaving the first line empty.
    var firstIndent: CGFloat = 0

    /// Line extents for words of `widths` (the layout's own rule, for measuring without views); an empty first line
    /// has `minX == maxX`.
    static func lines(widths: [CGFloat], spacing: CGFloat, maxWidth: CGFloat, firstIndent: CGFloat) -> [(minX: CGFloat, maxX: CGFloat)] {
        var lines: [(minX: CGFloat, maxX: CGFloat)] = []
        var start = firstIndent, end = firstIndent, empty = true
        for width in widths {
            let x = empty ? start : end + spacing
            if empty, lines.isEmpty, firstIndent > 0, x + width > maxWidth {
                lines.append((start, start))
                start = 0
                end = width
            } else if !empty, x + width > maxWidth {
                lines.append((start, end))
                start = 0
                end = width
            } else {
                end = x + width
            }
            empty = false
        }
        if !empty { lines.append((start, end)) }
        return lines
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let lines = arrange(subviews, limit: limit(proposal))
        guard let last = lines.last else { return .zero }
        return CGSize(width: lines.map(\.width).max() ?? 0, height: last.y + last.height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for line in arrange(subviews, limit: limit(proposal)) {
            for item in line.items {
                subviews[item.index].place(at: CGPoint(x: bounds.minX + item.x, y: bounds.minY + line.y + (line.height - item.size.height)),
                                           anchor: .topLeading, proposal: ProposedViewSize(item.size))
            }
        }
    }

    private func limit(_ proposal: ProposedViewSize) -> CGFloat {
        maxWidth ?? proposal.width ?? .infinity
    }

    private struct Line {
        var items: [(index: Int, x: CGFloat, size: CGSize)] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
        var y: CGFloat = 0
    }

    private func arrange(_ subviews: Subviews, limit maxWidth: CGFloat) -> [Line] {
        var lines: [Line] = []
        var line = Line()
        for index in subviews.indices {
            var size = subviews[index].sizeThatFits(.unspecified)
            if size.width > maxWidth { size = subviews[index].sizeThatFits(ProposedViewSize(width: maxWidth, height: nil)) }
            let x = line.items.isEmpty ? (lines.isEmpty ? firstIndent : 0) : line.width + spacing
            if line.items.isEmpty, lines.isEmpty, firstIndent > 0, x + size.width > maxWidth {
                // No room after the indent: an empty first line, the word starts the next one.
                lines.append(Line(width: firstIndent, height: size.height, y: 0))
                line = Line(y: size.height + lineSpacing)
                line.items.append((index, 0, size))
                line.width = size.width
            } else if !line.items.isEmpty, x + size.width > maxWidth {
                let y = line.y + line.height + lineSpacing
                lines.append(line)
                line = Line(y: y)
                line.items.append((index, 0, size))
                line.width = size.width
            } else {
                line.items.append((index, x, size))
                line.width = x + size.width
            }
            line.height = max(line.height, size.height)
        }
        if !line.items.isEmpty { lines.append(line) }
        return lines
    }
}

/// The glow's colors: the caret and the bubble's rim, the halo, and the tint new words arrive in. The cool blues of
/// the app's night sky (the onboarding and Settings background), as saturated and light as the Apple Intelligence
/// palette was: no dim navy (greys out on white), no cyan (turns turquoise in the EDR lift and vanishes on white),
/// no violet (reads warm against the sky).
enum GlowPalette {
    static let colors: [NSColor] = [
        NSColor(srgbRed: 0.24, green: 0.52, blue: 1.00, alpha: 1), // #3D85FF azure
        NSColor(srgbRed: 0.55, green: 0.72, blue: 1.00, alpha: 1), // #8CB8FF moonlit blue
        NSColor(srgbRed: 0.38, green: 0.50, blue: 1.00, alpha: 1), // #6180FF periwinkle
        NSColor(srgbRed: 0.20, green: 0.38, blue: 1.00, alpha: 1), // #3361FF electric blue
        NSColor(srgbRed: 0.36, green: 0.62, blue: 1.00, alpha: 1), // #5C9EFF cornflower
        NSColor(srgbRed: 0.30, green: 0.44, blue: 1.00, alpha: 1), // #4D70FF royal blue
    ]

    /// A problem instead of dictated text (`CaretOverlay.warn`): ambers, from gold to a deep orange that still reads
    /// on white (plain yellow vanishes there).
    static let warningColors: [NSColor] = [
        NSColor(srgbRed: 1.00, green: 0.69, blue: 0.13, alpha: 1), // #FFB020 amber
        NSColor(srgbRed: 1.00, green: 0.81, blue: 0.40, alpha: 1), // #FFCF66 pale amber
        NSColor(srgbRed: 1.00, green: 0.60, blue: 0.12, alpha: 1), // #FF991F tangerine
        NSColor(srgbRed: 1.00, green: 0.54, blue: 0.00, alpha: 1), // #FF8A00 deep orange
        NSColor(srgbRed: 1.00, green: 0.76, blue: 0.24, alpha: 1), // #FFC23D gold
        NSColor(srgbRed: 1.00, green: 0.65, blue: 0.20, alpha: 1), // #FFA633 marigold
    ]

    /// How much brighter than SDR white the glow may go on macOS 26+ (`conicColors`): a light lift that makes the
    /// overlay read as above everything on an EDR-capable display, tamed further by `.constrainedHigh`.
    static let headroom: Float = 1.6

    /// Closed loop for conic gradients (last stop = first, no seam). macOS 26+: lifted into EDR by `headroom`, for a
    /// layer with `preferredDynamicRange` above standard.
    static var conicColors: [CGColor] { conic(colors) }
    static var warningConicColors: [CGColor] { conic(warningColors) }

    private static func conic(_ colors: [NSColor]) -> [CGColor] {
        let loop = colors + [colors[0]]
        guard #available(macOS 26, *), let space = CGColorSpace(name: CGColorSpace.extendedLinearSRGB) else {
            return loop.map(\.cgColor)
        }
        return loop.map { color in
            let srgb = color.usingColorSpace(.sRGB) ?? color
            // Linear light × headroom: the hue stays, the brightness goes past 1.0.
            func lift(_ c: CGFloat) -> CGFloat {
                let linear = c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
                return linear * CGFloat(headroom)
            }
            return CGColor(headroom: headroom, colorSpace: space, red: lift(srgb.redComponent), green: lift(srgb.greenComponent),
                           blue: lift(srgb.blueComponent), alpha: 1) ?? color.cgColor
        }
    }

    /// New words arrive tinted, then settle into the text color: saturated blues on a light bubble, moonlit ones on a
    /// dark bubble (saturated blue on dark blue, onboarding's sky bubble, is unreadable).
    /// `warning`: ambers, darkened on a light bubble.
    static func textGradient(dark: Bool, warning: Bool = false) -> LinearGradient {
        let stops = switch (dark, warning) {
        case (true, false): [colors[1], NSColor(srgbRed: 0.80, green: 0.87, blue: 1.00, alpha: 1), colors[1]]
        case (false, false): [colors[0], colors[3], colors[4]]
        case (true, true): [warningColors[1], NSColor(srgbRed: 1.00, green: 0.90, blue: 0.70, alpha: 1), warningColors[1]]
        case (false, true): [NSColor(srgbRed: 0.85, green: 0.45, blue: 0.00, alpha: 1), NSColor(srgbRed: 0.78, green: 0.38, blue: 0.00, alpha: 1),
                             NSColor(srgbRed: 0.85, green: 0.45, blue: 0.00, alpha: 1)]
        }
        return LinearGradient(colors: stops.map { Color(nsColor: $0) }, startPoint: .leading, endPoint: .trailing)
    }
}
