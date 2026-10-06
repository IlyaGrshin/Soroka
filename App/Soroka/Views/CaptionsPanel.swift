import AppKit
import SorokaCalls
import SorokaInference
import SwiftUI

/// Live captions: a floating Liquid Glass panel (`NSGlassEffectView`) with the other side's speech by speaker.
/// Committed text is primary, the volatile tail (RU captions: words not yet agreed on) is secondary.
/// Resizable and movable unless click-through is on (Settings → Звонки); the frame is remembered.
@MainActor
final class CaptionsPanel {
    private let panel: NSPanel
    private let model = CaptionsModel()
    private var defaultsObserver: NSObjectProtocol?
    private static let frameName = "SorokaCaptionsPanel"
    private static let defaultSize = NSSize(width: 720, height: 132)
    /// The panel's close button (shown on hover when the panel takes clicks).
    var onClose: (() -> Void)? {
        get { model.onClose }
        set { model.onClose = newValue }
    }

    init() {
        panel = NSPanel(contentRect: NSRect(origin: .zero, size: Self.defaultSize),
                        styleMask: [.nonactivatingPanel, .titled, .fullSizeContentView, .resizable],
                        backing: .buffered, defer: true)
        panel.isFloatingPanel = true
        panel.level = .statusBar
        panel.hidesOnDeactivate = false
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.standardWindowButton(.closeButton)?.isHidden = true
        panel.standardWindowButton(.miniaturizeButton)?.isHidden = true
        panel.standardWindowButton(.zoomButton)?.isHidden = true
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.isMovableByWindowBackground = true
        // Two lines of the largest text size plus the speaker label.
        panel.minSize = NSSize(width: 360, height: 104)
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let glass = NSGlassEffectView()
        glass.cornerRadius = 22
        let hosting = NSHostingView(rootView: CaptionsView(model: model))
        hosting.sizingOptions = []
        hosting.safeAreaRegions = [] // full-size content: no title bar inset
        glass.contentView = hosting
        panel.contentView = glass
        hosting.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            hosting.leadingAnchor.constraint(equalTo: glass.leadingAnchor),
            hosting.trailingAnchor.constraint(equalTo: glass.trailingAnchor),
            hosting.topAnchor.constraint(equalTo: glass.topAnchor),
            hosting.bottomAnchor.constraint(equalTo: glass.bottomAnchor),
        ])

        applyClickThrough()
        defaultsObserver = NotificationCenter.default.addObserver(
            forName: UserDefaults.didChangeNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.applyClickThrough() }
        }
    }

    /// Shows the panel right away with «Готовлю модели…» while the captions engines load (`markReady()` after).
    func showPreparing() {
        show()
        model.preparing = true
        model.preparingSince = .now
    }

    func markReady() { model.preparing = false }

    func show() {
        model.reset()
        aligner = CaptionSpeakerAligner()
        volatileTail = ""
        if !panel.setFrameUsingName(Self.frameName), let screen = NSScreen.main?.visibleFrame {
            let size = Self.defaultSize
            panel.setFrame(NSRect(x: screen.midX - size.width / 2, y: screen.minY + 40, width: size.width, height: size.height),
                           display: true)
        }
        panel.setFrameAutosaveName(Self.frameName)
        // Shown again while still on screen (captions restarted, or fading out): no blink through transparent.
        if !panel.isVisible { panel.alphaValue = 0 }
        panel.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.25
            panel.animator().alphaValue = 1
        }
    }

    /// Committed words → speakers by time (live labels arrive ≈ 1–1.5 s after the speech).
    private var aligner = CaptionSpeakerAligner()
    private var volatileTail = ""
    /// Every committed piece with its speaker and times (developer tools: `DevCallCapture.caption`).
    var onCommitted: ((CaptionSpeakerAligner.Piece) -> Void)?

    /// Committed caption text (with word times for RU captions) plus the current volatile tail. Words whose
    /// speaker is not known yet stay in the secondary-styled tail until the labels catch up.
    func update(_ update: LiveCaptions.Update) {
        #if DEBUG
        // Which recognizer produced this text (auto captions report the language they switched to).
        if let language = update.language { model.currentEngine = language == .en ? "Parakeet EN" : "GigaAM RU" }
        #endif
        if !update.words.isEmpty {
            apply(aligner.add(words: update.words))
        } else if !update.committed.isEmpty {
            apply(aligner.add(text: update.committed))
        }
        volatileTail = update.volatile
        model.volatile = aligner.pendingText + volatileTail
    }

    /// Confirmed live speaker labels (`LiveSpeakerLabeller`).
    func addSpeakerLabels(_ labels: LiveSpeakerLabels) {
        apply(aligner.add(labels))
        model.volatile = aligner.pendingText + volatileTail
    }

    /// Shows words still waiting for a label (captions ended).
    func flush() {
        apply(aligner.flush())
        model.volatile = volatileTail
    }

    /// A new labelled line only on a confirmed change of speaker; text before the first label gets the first label.
    private func apply(_ pieces: [CaptionSpeakerAligner.Piece]) {
        for piece in pieces {
            onCommitted?(piece)
            if let speaker = piece.speaker, speaker != model.lines.last?.speaker {
                model.startLine(speaker: speaker)
            }
            model.appendCommitted(piece.text)
        }
    }

    func hide() {
        let panel = panel
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.2
            panel.animator().alphaValue = 0
        } completionHandler: {
            MainActor.assumeIsolated { if panel.alphaValue == 0 { panel.orderOut(nil) } }
        }
    }

    private func applyClickThrough() {
        let clickThrough = UserDefaults.standard.bool(forKey: SettingsKey.captionsClickThrough)
        panel.ignoresMouseEvents = clickThrough
        model.clickThrough = clickThrough
        model.textSize = CaptionsTextSize(rawValue: UserDefaults.standard.string(forKey: SettingsKey.captionsTextSize) ?? "") ?? .medium
    }
}

/// Caption text size (Settings → Звонки).
enum CaptionsTextSize: String, CaseIterable, Identifiable {
    case small, medium, large
    var id: String { rawValue }

    var title: String {
        switch self {
        case .small: String(localized: "Мелкий", comment: "Captions text size")
        case .medium: String(localized: "Средний", comment: "Captions text size")
        case .large: String(localized: "Крупный", comment: "Captions text size")
        }
    }

    var font: Font {
        switch self {
        case .small: .title3
        case .medium: .title2
        case .large: .title
        }
    }
}

@MainActor @Observable
final class CaptionsModel {
    struct Line: Identifiable {
        let id: Int
        /// Live diarization index (`Speaker.remote`), nil when speakers are not separated.
        var speaker: Int?
        var text: String
        /// Debug builds: recognizers whose text is in this line, in order (shown next to the speaker).
        var engines: [String] = []
    }

    /// Debug builds: the recognizer of the latest caption text.
    var currentEngine: String?

    var lines: [Line] = []
    var volatile = ""
    var clickThrough = true
    /// Models are still loading / being prepared for this Mac (first run after install or an OS update).
    var preparing = false
    /// When `preparing` began (elapsed time when no estimate is known).
    var preparingSince = Date()
    var textSize = CaptionsTextSize.medium
    /// The close button's action (`CaptionsPanel.onClose`).
    @ObservationIgnored var onClose: (() -> Void)?
    private var nextID = 0

    func reset() {
        lines = []
        volatile = ""
        preparing = false
    }

    func startLine(speaker: Int?) {
        // An empty line (no text yet) just changes its speaker; so does unlabelled text before the first label.
        if let last = lines.indices.last, lines[last].text.isEmpty || lines[last].speaker == nil && lines.count == 1 {
            lines[last].speaker = speaker
            return
        }
        // GigaAM marks a change of speaker in dialogue with a dash; the line break already says it.
        if let last = lines.indices.last { lines[last].text = Self.trimmingDialogueDash(lines[last].text, leading: false) }
        lines.append(Line(id: nextID, speaker: speaker, text: ""))
        nextID += 1
        if lines.count > 30 { lines.removeFirst(lines.count - 30) }
    }

    /// Drops a dialogue dash ("— ", "– ", "- ") at the start of a speaker's line or dangling at the end of the previous one.
    static func trimmingDialogueDash(_ text: String, leading: Bool) -> String {
        let dashes: Set<Character> = ["—", "–", "-"]
        if leading {
            var rest = Substring(text).drop { $0 == " " }
            if let first = rest.first, dashes.contains(first) { rest = rest.dropFirst().drop { $0 == " " } }
            return String(rest)
        }
        var rest = Substring(text)
        while let last = rest.last, last == " " { rest = rest.dropLast() }
        if let last = rest.last, dashes.contains(last) { rest = rest.dropLast(); while rest.last == " " { rest = rest.dropLast() } }
        return String(rest)
    }

    func appendCommitted(_ piece: String) {
        if lines.isEmpty { startLine(speaker: nil) }
        // Punctuation that closes the previous speaker's sentence ("Yes" | ". We have…") stays on that line.
        var piece = piece
        if lines[lines.count - 1].text.isEmpty, lines.count > 1 {
            let closing: Set<Character> = [".", ",", "!", "?", ";", ":", "…"]
            let trimmed = piece.drop { $0 == " " }
            let punctuation = trimmed.prefix { closing.contains($0) }
            if !punctuation.isEmpty {
                lines[lines.count - 2].text += punctuation
                piece = String(trimmed.dropFirst(punctuation.count))
            }
        }
        var text = lines[lines.count - 1].text + piece
        if lines[lines.count - 1].text.isEmpty { text = Self.trimmingDialogueDash(text, leading: true) }
        // Long monologues: keep the tail (the panel shows the last lines anyway).
        if text.count > 1200 { text = String(text.suffix(900)) }
        lines[lines.count - 1].text = text
        if let engine = currentEngine, lines[lines.count - 1].engines.last != engine { lines[lines.count - 1].engines.append(engine) }
    }
}

struct CaptionsView: View {
    let model: CaptionsModel
    var preparation = ModelPreparation.shared
    @State private var hovering = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// Height of the lines' stack; a growth that is not a new line (the current line wrapped) is absorbed by `lift`
    /// and eased away, so the text scrolls up smoothly instead of jumping a whole line.
    @State private var contentHeight: CGFloat = 0
    @State private var measuredLastLine: Int?
    @State private var lift: CGFloat = 0

    var body: some View {
        Group {
            if model.preparing {
                VStack(spacing: 4) {
                    Label("Готовлю модели…", systemImage: "cpu")
                        .symbolEffect(.pulse, options: .repeating, isActive: !reduceMotion)
                    CaptionsPreparingDetail(preparation: preparation, since: model.preparingSince)
                        .font(.callout)
                }
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if model.lines.allSatisfy({ $0.text.isEmpty }) && model.volatile.isEmpty {
                Label("Слушаю собеседников…", systemImage: "waveform")
                    .symbolEffect(.variableColor.iterative.dimInactiveLayers, isActive: !reduceMotion)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                // Newest at the bottom: the scroll view stays pinned to the end as text grows (also when the panel
                // is resized), older text slides up and fades out under the top edge.
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(model.lines.isEmpty ? [CaptionsModel.Line(id: -1, speaker: nil, text: "")] : model.lines) { line in
                            let last = line.id == (model.lines.last?.id ?? -1)
                            CaptionLine(speaker: line.speaker, text: line.text, engines: line.engines,
                                        volatile: last
                                            ? (line.text.isEmpty ? CaptionsModel.trimmingDialogueDash(model.volatile, leading: true) : model.volatile)
                                            : "")
                                .accessibilityAddTraits(last ? .updatesFrequently : [])
                                .transition(reduceMotion ? .opacity
                                            : .asymmetric(insertion: .move(edge: .bottom).combined(with: .opacity), removal: .opacity))
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    // Only line insertions/removals and speaker labels animate here; text changes animate per run in
                    // `CaptionLine` (a whole-line cross-fade made shown words blink).
                    .animation(reduceMotion ? .easeOut(duration: 0.2) : .smooth(duration: 0.35), value: model.lines.map(\.id))
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { absorbGrowth(to: $0) }
                    .offset(y: lift)
                }
                .defaultScrollAnchor(.bottom)
                .defaultScrollAnchor(.bottom, for: .sizeChanges)
                .scrollIndicators(.hidden)
                .scrollDisabled(model.clickThrough)
                .mask {
                    LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.22)],
                                   startPoint: .top, endPoint: .bottom)
                }
            }
        }
        .font(model.textSize.font)
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .overlay(alignment: .topTrailing) {
            // Click-through panels get no hover: these appear only while the panel can be moved.
            if !model.clickThrough && hovering {
                HStack(spacing: 6) {
                    Button("Пропускать клики", systemImage: "pin") {
                        UserDefaults.standard.set(true, forKey: SettingsKey.captionsClickThrough)
                    }
                    .help("Закрепить субтитры: клики пойдут сквозь них. Отменить можно в Настройках → Звонки.")
                    if let close = model.onClose {
                        Button("Закрыть субтитры", systemImage: "xmark", action: close)
                            .help("Закрыть субтитры. Запись звонка, если она идёт, продолжится.")
                    }
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.glass)
                .controlSize(.small)
                .padding(8)
                .transition(.opacity)
            }
        }
        .onHover { hovering = $0 }
        .animation(.easeOut(duration: 0.15), value: hovering)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Субтитры")
    }

    /// The stack grew without a new line (the current line wrapped): keep the text where it was for a frame, then
    /// ease it up. Only the offset animates; the words themselves never re-render.
    private func absorbGrowth(to height: CGFloat) {
        let old = contentHeight
        let lastLine = model.lines.last?.id
        contentHeight = height
        defer { measuredLastLine = lastLine }
        guard !reduceMotion, old > 0, height > old, lastLine == measuredLastLine else { return }
        var still = Transaction()
        still.disablesAnimations = true
        withTransaction(still) { lift += height - old }
        withAnimation(.smooth(duration: 0.3)) { lift = 0 }
    }
}

/// Under «Готовлю модели…»: the time left by the estimates (models being prepared for this Mac), else the elapsed time.
struct CaptionsPreparingDetail: View {
    let preparation: ModelPreparation
    let since: Date

    var body: some View {
        if let summary = preparation.summary {
            HStack(spacing: 4) {
                summary.bridgedOnly ? Text("Почти готово ·") : Text("Первый запуск на этом Mac ·")
                PreparationETAText(remaining: summary.remaining, overdue: summary.overdue)
            }
        } else {
            HStack(spacing: 4) {
                Text("Загружаю распознавание ·")
                ElapsedText(since: since)
            }
        }
    }
}

/// One speaker's line: a coloured name label, committed text, then the volatile tail dimmed.
/// Text animates per run (`CaptionTextRenderer`): newly committed words "solidify" from the dimmed tail style into the
/// primary style, newly appended tail words fade and rise in; text already on screen never re-draws or blinks.
struct CaptionLine: View {
    let speaker: Int?
    let text: String
    /// Debug builds: recognizer(s) of this line, shown in brackets after the speaker.
    var engines: [String] = []
    let volatile: String

    /// Committed characters already shown solid; the rest of `text` is solidifying.
    @State private var settled: Int?
    /// Characters of the whole visible line (committed + tail) that were already on screen before the last update;
    /// only what follows them fades in. Words moving from the tail into committed text are not "new".
    @State private var visible: Int?
    @State private var progress = 1.0
    @State private var generation = 0

    var body: some View {
        let settledCount = min(settled ?? text.count, text.count)
        let freshTail = min(max((visible ?? (text.count + volatile.count)) - text.count, 0), volatile.count)
        VStack(alignment: .leading, spacing: 2) {
            if let speaker {
                let s = Speaker.remote(speaker)
                // Colour only on the dot: palette colours on glass fail contrast as text.
                HStack(spacing: 6) {
                    Circle().fill(s.tint).frame(width: 7, height: 7)
                    // Debug engine names in brackets are diagnostics, not UI copy.
                    Text(verbatim: engines.isEmpty ? s.label : "\(s.label) (\(engines.joined(separator: " → ")))")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                }
                .transition(.opacity)
            }
            Text("""
                \(Text(text.prefix(settledCount)))\
                \(Text(text.dropFirst(settledCount)).customAttribute(CaptionSolidify()))\
                \(Text(volatile.prefix(freshTail)).foregroundStyle(.secondary))\
                \(Text(volatile.dropFirst(freshTail)).foregroundStyle(.secondary))
                """)
                .foregroundStyle(.primary)
                .fontWeight(.medium)
                .lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textRenderer(CaptionTextRenderer(progress: progress))
        }
        .animation(.smooth(duration: 0.3), value: speaker)
        .accessibilityElement(children: .combine)
        // One restart per update even when committed text and tail change together.
        .onChange(of: LineContent(text: text, volatile: volatile)) { old, new in restart(from: old, to: new) }
    }

    private struct LineContent: Equatable {
        var text: String
        var volatile: String
    }

    /// Starts a new 0 → 1 run for what changed since the previous update (what was fresh before is now settled).
    private func restart(from old: LineContent, to new: LineContent) {
        let newSettled = new.text.hasPrefix(old.text) ? old.text.count : new.text.count
        let newVisible = commonPrefixCount(old.text + old.volatile, new.text + new.volatile)
        if newSettled == new.text.count, newVisible >= new.text.count + new.volatile.count {
            // Nothing new to reveal (e.g. the tail only got shorter): no animation at all.
            settled = newSettled
            visible = newVisible
            return
        }
        generation += 1
        let current = generation
        var reset = Transaction()
        reset.disablesAnimations = true
        withTransaction(reset) {
            settled = newSettled
            visible = newVisible
            progress = 0
        }
        Task { @MainActor in
            guard current == generation else { return }
            withAnimation(.easeOut(duration: 0.3)) { progress = 1 }
        }
    }

    private func commonPrefixCount(_ a: String, _ b: String) -> Int {
        zip(a, b).prefix { $0 == $1 }.count
    }
}

struct CaptionSolidify: TextAttribute {}

/// Draws caption runs: plain runs as is, `CaptionSolidify` from tail opacity to full (the only word animation —
/// new tail words just appear). `progress` is the animatable 0 → 1 of the latest update.
struct CaptionTextRenderer: TextRenderer, Animatable {
    var progress: Double

    var animatableData: Double {
        get { progress }
        set { progress = newValue }
    }

    func draw(layout: Text.Layout, in context: inout GraphicsContext) {
        for line in layout {
            for run in line {
                if run[CaptionSolidify.self] != nil {
                    var c = context
                    c.opacity = 0.55 + 0.45 * progress
                    c.draw(run)
                } else {
                    context.draw(run)
                }
            }
        }
    }
}

#if DEBUG
@MainActor
private func sampleCaptions(clickThrough: Bool = true) -> CaptionsModel {
    let m = CaptionsModel()
    m.startLine(speaker: 0)
    m.appendCommitted("Давайте начнём с итогов прошлой недели: релиз ушёл в четверг, жалоб пока нет.")
    m.startLine(speaker: 1)
    m.appendCommitted("Отлично. Тогда по плану на эту неделю — у нас остаётся экспорт и")
    m.volatile = " поиск по расшифровкам"
    m.clickThrough = clickThrough
    return m
}

#Preview("Субтитры") {
    CaptionsView(model: sampleCaptions())
        .frame(width: 720, height: 150)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(30)
        .background(LinearGradient(colors: [.indigo, .teal], startPoint: .topLeading, endPoint: .bottomTrailing))
}

#Preview("Субтитры — подготовка") {
    let m = CaptionsModel()
    m.preparing = true
    return CaptionsView(model: m)
        .frame(width: 720, height: 100)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(30)
}

#Preview("Субтитры — ожидание") {
    CaptionsView(model: CaptionsModel())
        .frame(width: 720, height: 100)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(30)
}
#endif
