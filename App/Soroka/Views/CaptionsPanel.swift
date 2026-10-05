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
        panel.minSize = NSSize(width: 360, height: 72)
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
        panel.orderFrontRegardless()
    }

    /// Committed words → speakers by time (live labels arrive ≈ 1–1.5 s after the speech).
    private var aligner = CaptionSpeakerAligner()
    private var volatileTail = ""

    /// Committed caption text (with word times for RU captions) plus the current volatile tail. Words whose
    /// speaker is not known yet stay in the secondary-styled tail until the labels catch up.
    func update(_ update: LiveCaptions.Update) {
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
            if let speaker = piece.speaker, speaker != model.lines.last?.speaker {
                model.startLine(speaker: speaker)
            }
            model.appendCommitted(piece.text)
        }
    }

    func hide() { panel.orderOut(nil) }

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
        case .small: "Мелкий"
        case .medium: "Средний"
        case .large: "Крупный"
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
    }

    var lines: [Line] = []
    var volatile = ""
    var clickThrough = true
    var textSize = CaptionsTextSize.medium
    private var nextID = 0

    func reset() {
        lines = []
        volatile = ""
    }

    func startLine(speaker: Int?) {
        // An empty line (no text yet) just changes its speaker; so does unlabelled text before the first label.
        if let last = lines.indices.last, lines[last].text.isEmpty || lines[last].speaker == nil && lines.count == 1 {
            lines[last].speaker = speaker
            return
        }
        lines.append(Line(id: nextID, speaker: speaker, text: ""))
        nextID += 1
        if lines.count > 30 { lines.removeFirst(lines.count - 30) }
    }

    func appendCommitted(_ piece: String) {
        if lines.isEmpty { startLine(speaker: nil) }
        var text = lines[lines.count - 1].text + piece
        if lines[lines.count - 1].text.isEmpty { text = String(text.drop { $0 == " " }) }
        // Long monologues: keep the tail (the panel shows the last lines anyway).
        if text.count > 1200 { text = String(text.suffix(900)) }
        lines[lines.count - 1].text = text
    }
}

struct CaptionsView: View {
    let model: CaptionsModel
    @State private var hovering = false

    var body: some View {
        Group {
            if model.lines.allSatisfy({ $0.text.isEmpty }) && model.volatile.isEmpty {
                Label("Слушаю собеседников…", systemImage: "waveform")
                    .symbolEffect(.variableColor.iterative.dimInactiveLayers)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                // Newest at the bottom: the scroll view stays pinned to the end as text grows (also when the panel
                // is resized), older text slides up and fades out under the top edge.
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(model.lines.isEmpty ? [CaptionsModel.Line(id: -1, speaker: nil, text: "")] : model.lines) { line in
                            CaptionLine(speaker: line.speaker, text: line.text,
                                        volatile: line.id == (model.lines.last?.id ?? -1) ? model.volatile : "")
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .animation(.smooth(duration: 0.3), value: model.lines.last?.text)
                    .animation(.smooth(duration: 0.3), value: model.volatile)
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
            if !model.clickThrough && hovering {
                Button("Пропускать клики", systemImage: "pin") {
                    UserDefaults.standard.set(true, forKey: SettingsKey.captionsClickThrough)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.glass)
                .controlSize(.small)
                .help("Закрепить: субтитры перестанут перехватывать клики (вернуть — в Настройках → Звонки)")
                .padding(8)
                .transition(.opacity)
            }
        }
        .onHover { hovering = $0 }
        .animation(.easeOut(duration: 0.15), value: hovering)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Субтитры")
    }
}

/// One speaker's line: a coloured name label, committed text, then the volatile tail dimmed.
struct CaptionLine: View {
    let speaker: Int?
    let text: String
    let volatile: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            if let speaker {
                let s = Speaker.remote(speaker)
                Text(s.label)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(s.tint)
            }
            Text("\(Text(text).foregroundStyle(.primary))\(Text(volatile).foregroundStyle(.secondary))")
                .fontWeight(.medium)
                .lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentTransition(.opacity)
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

#Preview("Субтитры — ожидание") {
    CaptionsView(model: CaptionsModel())
        .frame(width: 720, height: 100)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(30)
}
#endif
