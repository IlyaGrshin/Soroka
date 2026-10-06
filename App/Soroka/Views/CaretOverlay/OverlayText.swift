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

    /// How removed words leave: a revision cross-fades in place, a commit flows left into the caret.
    enum Exit { case revise, commit }

    private(set) var words: [Word] = []
    var exit: Exit = .revise
    /// Top-left of the text block.
    var origin: CGPoint = .zero
    var maxWidth: CGFloat = 420
    var fontSize: CGFloat = 15
    var reduceMotion = false

    var font: NSFont { .systemFont(ofSize: fontSize, weight: .medium) }
    var lineHeight: CGFloat { ceil(font.ascender - font.descender + font.leading) }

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
            // A short cascade: a word arriving with others never waits more than 90 ms.
            return Word(id: id, text: token, delay: reduceMotion ? 0 : Double(min(fresh, 3)) * 0.03,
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
        WordFlow(spacing: model.fontSize * 0.28, lineSpacing: 2, maxWidth: model.maxWidth) {
            ForEach(model.words) { word in
                WordView(text: word.text, volatile: word.volatile, reduceMotion: model.reduceMotion)
                    .transition(transition(for: word))
            }
        }
        .font(Font(model.font))
        .fixedSize()
        .onGeometryChange(for: CGSize.self) { $0.size } action: { onSize($0) }
        .offset(x: model.origin.x, y: model.origin.y)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func transition(for word: OverlayTextModel.Word) -> AnyTransition {
        if model.reduceMotion {
            return AnyTransition.opacity.animation(.easeOut(duration: 0.2))
        }
        let insertion = AnyTransition.modifier(active: WordEffect(opacity: 0, x: 0, y: model.fontSize * 0.45, scale: 0.96, blur: 3),
                                               identity: WordEffect())
            .animation(.spring(duration: 0.42, bounce: 0).delay(word.delay))
        let removal: AnyTransition = switch model.exit {
        case .revise:
            AnyTransition.modifier(active: WordEffect(opacity: 0, x: 0, y: -model.fontSize * 0.3, scale: 1, blur: 2),
                                   identity: WordEffect())
                .animation(.easeOut(duration: 0.18))
        case .commit:
            AnyTransition.modifier(active: WordEffect(opacity: 0, x: -model.fontSize * 0.9, y: 0, scale: 0.82, blur: 1.5),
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
    let reduceMotion: Bool
    @State private var settled = false

    var body: some View {
        Text(text)
            .foregroundStyle(settled ? AnyShapeStyle(volatile ? .secondary : .primary) : AnyShapeStyle(GlowPalette.textGradient))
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
            let x = line.items.isEmpty ? 0 : line.width + spacing
            if !line.items.isEmpty, x + size.width > maxWidth {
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

/// Colors of the Apple Intelligence / new Siri edge glow.
enum GlowPalette {
    static let colors: [NSColor] = [
        NSColor(srgbRed: 0.737, green: 0.510, blue: 0.953, alpha: 1), // #BC82F3 lavender
        NSColor(srgbRed: 0.961, green: 0.725, blue: 0.918, alpha: 1), // #F5B9EA pink
        NSColor(srgbRed: 0.553, green: 0.624, blue: 1.000, alpha: 1), // #8D9FFF periwinkle
        NSColor(srgbRed: 1.000, green: 0.404, blue: 0.471, alpha: 1), // #FF6778 coral
        NSColor(srgbRed: 1.000, green: 0.729, blue: 0.443, alpha: 1), // #FFBA71 apricot
        NSColor(srgbRed: 0.776, green: 0.525, blue: 1.000, alpha: 1), // #C686FF violet
    ]

    /// Closed loop for conic gradients (last stop = first, no seam).
    static var conicColors: [CGColor] { (colors + [colors[0]]).map(\.cgColor) }

    static let textGradient = LinearGradient(colors: [Color(nsColor: colors[0]), Color(nsColor: colors[3]), Color(nsColor: colors[4])],
                                             startPoint: .leading, endPoint: .trailing)
}
