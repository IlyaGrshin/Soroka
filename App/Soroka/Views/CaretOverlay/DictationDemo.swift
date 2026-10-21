import AppKit
import SorokaInput
import SwiftUI

/// The scripted dictation: partial hypotheses growing word by word (with one revision, like a real recognizer),
/// then each sentence committed as a segment. Localized: an English UI dictates in English.
enum DemoScript {
    static var sentences: [[String]] {
        [
            String(localized: "Привет! Это Сорока, диктовка прямо у курсора.", comment: "Dictation demo, sentence 1"),
            String(localized: "Слова появляются по одному и перетекают в поле, когда фраза готова.", comment: "Dictation demo, sentence 2"),
            String(localized: "Отпустите клавишу, и всё соберётся обратно в курсор.", comment: "Dictation demo, sentence 3"),
        ].map { $0.split(separator: " ").map(String.init) }
    }

    /// Onboarding's greeting, dictated into the first page: what the app is, that it needs no account and no network.
    static var welcome: [[String]] {
        [
            String(localized: "Привет! Это Сорока, диктовка, которая следует прямо за курсором.",
                           comment: "Onboarding greeting, sentence 1 (dictated on the first page)"),
            String(localized: "Аккаунт не нужен: распознавание идёт прямо на этом Mac.", comment: "Onboarding greeting, sentence 2"),
            String(localized: "Интернет тоже не нужен, достаточно один раз скачать модели.", comment: "Onboarding greeting, sentence 3"),
        ].map { $0.split(separator: " ").map(String.init) }
    }

    /// The recognizer's first guess for the app's name in sentence 1, fixed by the next partial.
    static var revision: String {
        String(localized: "Сорок", comment: "Dictation demo: a misheard first guess for «Сорока» in sentence 1, corrected a moment later")
    }

    /// Calls `emit(text, final)` for each sentence of `script`; returns early when cancelled.
    @MainActor
    static func play(_ script: [[String]] = sentences, _ emit: @MainActor (String, Bool) async -> Void) async {
        let pace: [UInt64] = [210, 170, 260, 190, 230, 160, 280, 200]
        let revision = revision
        for (number, words) in script.enumerated() {
            let revised = number == 0 ? words.firstIndex { $0.hasPrefix(revision) && $0 != revision } : nil
            var shown: [String] = []
            for (i, word) in words.enumerated() {
                if i == revised {
                    await emit((shown + [revision]).joined(separator: " "), false)
                    guard await pause(pace[i % pace.count]) else { return }
                }
                shown.append(word)
                await emit(shown.joined(separator: " "), false)
                guard await pause(pace[(i + 3) % pace.count]) else { return }
            }
            guard await pause(380) else { return }
            await emit(shown.joined(separator: " "), true)
            guard await pause(650) else { return }
        }
    }

    private static func pause(_ ms: UInt64) async -> Bool {
        try? await Task.sleep(for: .milliseconds(ms))
        return !Task.isCancelled
    }
}

/// A mock document (a real `NSTextView`, so the caret comes from its layout like Accessibility reports it for a real
/// field) with the caret overlay over it, playing `DemoScript` in a loop: each committed sentence flows from the
/// bubble into the text, which stays, and the caret moves to its end; after the release the document resets.
final class DemoStage: NSView {
    struct Layout {
        var size: CGSize
        var document: CGRect
        var font: NSFont
        var script: [[String]]
        var header: String?
        /// Extra space between lines (the greeting reads as a paragraph, not a field).
        var lineSpacing: CGFloat = 0
        /// Plays again after a pause; false: once, and the text stays.
        var loops = true
        /// The bubble's widest line (nil: the real overlay's).
        var bubbleWidth: CGFloat?
        /// The bubble's body mixed with the background (nil: the window's color).
        var tint: NSColor?
        /// Where the bubble must stay (nil: the whole stage): its own margins from the page's edges.
        var safeArea: CGRect?
        /// A phrase starting with less room than this left on the line starts a new line (no lone word at the end of
        /// one); nil: phrases always follow on.
        var newLineBelow: CGFloat?
        /// The bubble's words flow like the document's text (`CaretOverlayView.flowColumn`): from the caret to the
        /// column's edge, then from its start, the outline a staircase around the lines.
        var flow = false

        /// Soroka Dev's «Демо диктовки»: room for the widest bubble (≈ 440 pt) right of a caret at the end of the
        /// document's line, so it never shifts left over the text as it would at a screen edge.
        @MainActor static let window = Self(size: CGSize(width: 980, height: 320), document: CGRect(x: 120, y: 70, width: 400, height: 220),
                                            font: .systemFont(ofSize: 17), script: DemoScript.sentences, header: "Кому: команда")
        /// Onboarding's first page: the greeting dictated into the page itself, over the sky, once.
        @MainActor static var welcome: Self {
            let page = CGSize(width: OnboardingLayout.window.width,
                              height: OnboardingLayout.window.height - OnboardingLayout.titlebar - OnboardingLayout.tray)
            let column = CGRect(x: (page.width - OnboardingLayout.column) / 2, y: OnboardingLayout.top, width: OnboardingLayout.column,
                                height: page.height - OnboardingLayout.top)
            return Self(size: page, document: column, font: .systemFont(ofSize: 20, weight: .medium),
                        script: DemoScript.welcome, lineSpacing: 9, loops: false, bubbleWidth: OnboardingLayout.column - 60,
                        // The night sky's blue: the bubble belongs to the page.
                        tint: NSColor(srgbRed: 0.15, green: 0.24, blue: 0.52, alpha: 0.88),
                        // The text column (plus the edge margin the layout keeps inside it): with no room right of the
                        // caret the bubble starts the next line.
                        safeArea: column.insetBy(dx: -8, dy: 0), newLineBelow: 120, flow: true)
        }
    }

    let layout: Layout
    /// The document's text attributes, kept here: the view adopts the last insertion's (grey) as its own.
    private let textAttributes: [NSAttributedString.Key: Any]
    /// The text color as drawn in this stage's appearance (dynamic colors resolve against the wrong one when
    /// derived, e.g. with an alpha).
    private let ink: NSColor
    private let document: NSTextView
    private let overlay: CaretOverlayView
    private var loop: Task<Void, Never>?

    override var isFlipped: Bool { true }

    init(layout: Layout, dark: Bool) {
        self.layout = layout
        ink = dark ? NSColor(white: 0.93, alpha: 1) : NSColor(white: 0.1, alpha: 1)
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineSpacing = layout.lineSpacing
        textAttributes = [.font: layout.font, .foregroundColor: ink, .paragraphStyle: paragraph]
        document = NSTextView(frame: layout.document)
        var metrics = OverlayLayout.Metrics()
        if let width = layout.bubbleWidth { metrics.maxTextWidth = width }
        // Text wrapping like the document's: an even pad a little narrower than a bubble's, so the first line's left
        // edge stays about clear of the text before the caret (a space away).
        if layout.flow { metrics.paddingX = 8 }
        if layout.safeArea != nil {
            // A text column: a bubble with no room right of the caret starts the next line, a little below this one.
            metrics.dropsToLeadingEdge = true
            metrics.lineGap = 10
        }
        overlay = CaretOverlayView(frame: CGRect(origin: .zero, size: layout.size), metrics: metrics, bubbleTint: layout.tint)
        super.init(frame: CGRect(origin: .zero, size: layout.size))
        appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        if let title = layout.header {
            let header = NSTextField(labelWithString: title)
            header.textColor = .secondaryLabelColor
            header.frame = CGRect(x: layout.document.minX, y: layout.document.minY - 26, width: 300, height: 18)
            addSubview(header)
        }
        document.isEditable = false
        document.isSelectable = false
        document.drawsBackground = false
        document.textContainerInset = .zero
        document.textContainer?.lineFragmentPadding = 0
        document.typingAttributes = textAttributes
        document.setAccessibilityElement(false)
        addSubview(document)
        addSubview(overlay)
        if let safeArea = layout.safeArea { overlay.allowedArea = safeArea }
        if layout.flow {
            // The bubble's later lines start where the document's do: its words sit where they will go.
            let pad = overlay.metrics.paddingX
            overlay.flowColumn = (layout.document.minX - pad)...(layout.document.maxX + pad)
            overlay.flowLinePitch = ceil(document.layoutManager?.defaultLineHeight(for: layout.font) ?? layout.font.pointSize * 1.2)
                + layout.lineSpacing
        }
        start()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used") }

    func stop() { loop?.cancel() }

    private func start() {
        let layout = layout
        loop = Task { @MainActor [weak self] in
            while let self, !Task.isCancelled {
                self.document.string = ""
                try? await Task.sleep(for: .milliseconds(700))
                // A caret this tall sets the bubble's font to the document's size (`CaretOverlayView.fontSize`).
                self.overlay.show(caret: self.caret(), lineHeight: layout.font.pointSize / 0.8)
                try? await Task.sleep(for: .milliseconds(500))
                var phraseStart = true
                await DemoScript.play(layout.script) { text, final in
                    if phraseStart, !final, let room = layout.newLineBelow, !self.document.string.isEmpty,
                       layout.document.maxX - self.caret().minX < room {
                        self.document.textStorage?.append(NSAttributedString(string: "\n", attributes: self.textAttributes))
                        self.overlay.moveCaret(to: self.caret())
                    }
                    phraseStart = final
                    guard final else {
                        // The last word is still the recognizer's guess (dimmed), as in a live partial.
                        self.overlay.setText(text, volatileCount: 1)
                        return
                    }
                    self.overlay.setText(text)
                    try? await Task.sleep(for: .milliseconds(140))
                    // The text lands in the field and the bubble collapses straight to the caret at its end, the
                    // words flowing into it.
                    self.document.textStorage?.append(NSAttributedString(string: text + " ", attributes: self.textAttributes))
                    self.overlay.commit(toward: self.caret())
                }
                guard !Task.isCancelled else { return }
                await withCheckedContinuation { done in self.overlay.hide { done.resume() } }
                guard layout.loops else { return }
                try? await Task.sleep(for: .seconds(2.5))
            }
        }
    }

    /// The insertion point at the end of the document, in this view's coordinates.
    private func caret() -> CGRect {
        guard let manager = document.layoutManager, let container = document.textContainer else { return .zero }
        manager.ensureLayout(for: container)
        let origin = document.frame.origin
        let glyphs = manager.numberOfGlyphs
        let lineHeight = ceil(manager.defaultLineHeight(for: layout.font))
        guard glyphs > 0 else { return CGRect(x: origin.x, y: origin.y, width: 0, height: lineHeight) }
        // A new line just started: the start of the empty last line.
        if document.string.hasSuffix("\n") {
            let extra = manager.extraLineFragmentRect
            return CGRect(x: origin.x, y: origin.y + extra.minY, width: 0, height: lineHeight)
        }
        let last = manager.boundingRect(forGlyphRange: NSRange(location: glyphs - 1, length: 1), in: container)
        let line = manager.lineFragmentUsedRect(forGlyphAt: glyphs - 1, effectiveRange: nil)
        // The text's own height, not the line's extra spacing below it.
        return CGRect(x: origin.x + last.maxX, y: origin.y + line.minY, width: 0, height: min(line.height, lineHeight))
    }
}

struct DemoStageView: NSViewRepresentable {
    var layout = DemoStage.Layout.window
    var dark = false

    func makeNSView(context: Context) -> DemoStage { DemoStage(layout: layout, dark: dark) }
    func updateNSView(_ nsView: DemoStage, context: Context) {}
    static func dismantleNSView(_ nsView: DemoStage, coordinator: ()) { nsView.stop() }
}

/// Onboarding's first page: the greeting dictated into the page over the sky (how the app is used, before any
/// setup); it plays once and the text stays.
struct OnboardingWelcomeDictation: View {
    var body: some View {
        let layout = DemoStage.Layout.welcome
        DemoStageView(layout: layout, dark: true)
            .frame(width: layout.size.width, height: layout.size.height)
            .accessibilityElement()
            .accessibilityLabel(Text(verbatim: DemoScript.welcome.map { $0.joined(separator: " ") }.joined(separator: " ")))
    }
}
