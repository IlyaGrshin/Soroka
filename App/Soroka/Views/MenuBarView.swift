import SorokaInput
import SwiftUI

/// Menu bar window: what is needed right now (dictation status, the last dictation) and navigation; settings are in
/// Settings.
struct MenuBarView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StatusHeader(phase: model.phase)
            // First-run wait (downloads, then the dictation recognizer) or the quiet background line: the same
            // reading as onboarding, so there is one time left at a time.
            SetupStatusLine()
            if model.phase == .needsSetup {
                SetupSummary()
            } else if !model.lastText.isEmpty {
                LastDictation(text: model.lastText, latencyMs: model.lastLatencyMs)
            }
            Divider()
            HStack(spacing: 8) {
                Button { openSettings(); NSApp.activate() } label: {
                    Label("Настройки", systemImage: "gearshape").frame(maxWidth: .infinity)
                }
                .keyboardShortcut(",")
                #if DEBUG
                if DevTools.shared.enabled {
                    // Dev-only: not localized.
                    Button("Инструменты разработчика" as String, systemImage: "hammer") { open("devtools") }
                        .labelStyle(.iconOnly)
                        .help(Text(verbatim: "Инструменты разработчика"))
                }
                #endif
                if Updates.shared.isAvailable {
                    Button("Проверить обновления…", systemImage: "arrow.down.circle") { Updates.shared.checkForUpdates() }
                        .labelStyle(.iconOnly)
                        .help("Проверить обновления…")
                }
                Button("Выйти", systemImage: "power") { NSApplication.shared.terminate(nil) }
                    .labelStyle(.iconOnly)
                    .keyboardShortcut("q")
                    .help("Выйти из \(AppInfo.name)")
            }
            // The menu window is glass already: only the primary action gets a glass button.
            .buttonStyle(.bordered)
            .controlSize(.large)
        }
        .padding(16)
        .frame(width: 330)
    }

    private func open(_ id: String) {
        openWindow(id: id)
        NSApp.activate()
    }
}

/// App status, centered and large: it is how the app is used («Удерживайте Fn и говорите»). An animated symbol in a
/// tinted circle, the phase as the headline, the app's name under it.
struct StatusHeader: View {
    let phase: AppModel.Phase
    @ReduceMotion private var reduceMotion

    var body: some View {
        VStack(spacing: 8) {
            Image(systemName: phase.symbol)
                .font(.system(size: 26))
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(phase.tint)
                .symbolEffect(.variableColor.iterative.dimInactiveLayers, options: .repeating,
                              isActive: phase == .listening && !reduceMotion)
                .symbolEffect(.pulse, options: .repeating, isActive: (phase == .processing || phase == .starting) && !reduceMotion)
                .contentTransition(.symbolEffect(.replace))
                .frame(width: 56, height: 56)
                .background(phase.tint.opacity(0.15), in: .circle)
                .accessibilityHidden(true) // the title below says the same
            Text(phase.title)
                .font(.title3.weight(.semibold))
                .multilineTextAlignment(.center)
                .lineLimit(3)
                .fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
            if case .failed(let message) = phase {
                ErrorDetailsButton(details: message)
            }
            HStack(spacing: 6) {
                Text(AppInfo.name)
                #if DEBUG
                Text(verbatim: "Dev")
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 6).padding(.vertical, 1)
                    .background(.orange.opacity(0.2), in: .capsule)
                    .foregroundStyle(.orange)
                #endif
            }
            .font(.subheadline)
            .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 6)
        .animation(reduceMotion ? .easeOut(duration: 0.2) : .smooth, value: phase)
        .accessibilityElement(children: .contain)
    }
}

/// «Подробнее» next to a short error phrase: a popover with the full, selectable error text and a copy button.
struct ErrorDetailsButton: View {
    let details: String
    @State private var shown = false
    @State private var copied = false

    var body: some View {
        Button("Подробнее") { shown = true }
            .buttonStyle(.link)
            .font(.caption)
            .popover(isPresented: $shown, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Текст ошибки").font(.headline)
                        Spacer()
                        CopyButton(title: "Скопировать текст ошибки", copied: $copied) { Clipboard.copy(details) }
                    }
                    ScrollView {
                        Text(details)
                            .font(.callout)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 220)
                    .fixedSize(horizontal: false, vertical: true)
                }
                .padding(14)
                .frame(width: 320)
            }
    }
}

extension AppModel.Phase {
    var title: String {
        switch self {
        case .starting: String(localized: "Готовлю модели…", comment: "Dictation status")
        case .needsSetup: String(localized: "Нужна настройка", comment: "Dictation status")
        case .ready: String(localized: "Удерживайте \(DictationKey.current.name) и говорите", comment: "Dictation status; the argument is the dictation key")
        case .listening: String(localized: "Слушаю…", comment: "Dictation status")
        case .processing: String(localized: "Распознаю…", comment: "Dictation status")
        // The full error text is behind «Подробнее» (`ErrorDetailsButton`).
        case .failed: String(localized: "Диктовка не сработала. Попробуйте ещё раз.", comment: "Dictation status after an error")
        }
    }

    var symbol: String {
        switch self {
        case .starting: "hourglass"
        case .needsSetup: "exclamationmark.triangle.fill"
        case .ready: "waveform"
        case .listening: "waveform"
        case .processing: "ellipsis"
        case .failed: "exclamationmark.triangle.fill"
        }
    }

    var tint: Color {
        switch self {
        case .ready: .accentColor
        case .listening: .red
        case .processing: .orange
        case .failed, .needsSetup: .yellow
        case .starting: .secondary
        }
    }
}

/// The last dictated text with its latency and a copy button.
struct LastDictation: View {
    let text: String
    let latencyMs: Double?
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Последняя диктовка").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Spacer()
                CopyButton(title: "Скопировать текст", copied: $copied) { Clipboard.copy(text) }
            }
            Text(text)
                .lineLimit(4)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            if let latencyMs {
                Text("Отпускание клавиши → текст: \(latencyMs.millisecondsText)")
                    .font(.caption).monospacedDigit().foregroundStyle(.tertiary)
                    .contentTransition(.numericText())
                    .animation(.snappy, value: Int(latencyMs))
            }
        }
        .padding(12)
        .background(.fill.quaternary, in: .rect(cornerRadius: 14))
    }
}

/// Compact list of what is missing, with a button back into onboarding.
struct SetupSummary: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(missing, id: \.self) { item in
                SetupStatusLabel(state: .missing, text: item)
            }
            Button("Продолжить настройку…") {
                openWindow(id: "onboarding")
                NSApp.activate()
            }
            .glassButtonStyle(prominent: true)
            .padding(.top, 4)
        }
        .onAppear { model.refreshPermissions() }
    }

    private var missing: [String] {
        var items: [String] = []
        if !model.micGranted { items.append(String(localized: "Микрофон")) }
        if model.dictationKey.needsInputMonitoring, !model.inputMonitoringGranted { items.append(String(localized: "Мониторинг ввода для Fn")) }
        if !model.accessibilityGranted {
            items.append(AccessibilityGrant.isProtectionOverride
                ? String(localized: "Обход защиты системы и приложений") : String(localized: "Универсальный доступ"))
        }
        if !model.hasDictationModel { items.append(String(localized: "Модели не установлены")) }
        return items
    }
}

/// Menu bar icon: the app icon's magpie at rest (`MenuBarMagpie`, a template image), a symbol for every other dictation
/// state. The status item shows a static snapshot of the label (symbol effects do not
/// run there), so listening and recognizing step the symbol's variable value instead.
struct MenuBarIcon: View {
    let phase: AppModel.Phase
    /// `AppModel.menuBarSymbol`.
    let symbol: String?
    @State private var tick = 0
    @ReduceMotion private var reduceMotion

    /// Reduce Motion: the symbol stays still (full value).
    private var animated: Bool { (phase == .listening || phase == .processing) && !reduceMotion }

    /// Listening: the waveform bars fill up and back; recognizing: the dots fill one by one.
    private var value: Double? {
        if reduceMotion { return nil }
        return switch phase {
        case .listening: [0.25, 0.5, 0.75, 1, 0.75, 0.5][tick % 6]
        case .processing: [0.34, 0.67, 1][tick % 3]
        default: nil
        }
    }

    var body: some View {
        image
            .task(id: TaskKey(phase: phase, animated: animated)) {
                tick = 0
                guard animated else { return }
                // Calm steps: a faster flicker reads as nervous in the corner of the eye.
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(phase == .listening ? 240 : 280))
                    tick += 1
                }
            }
            .accessibilityLabel("\(AppInfo.name): \(phase.title)")
    }

    private var image: Image {
        if let symbol { Image(systemName: symbol, variableValue: value) } else { Image("MenuBarMagpie") }
    }

    private struct TaskKey: Equatable {
        let phase: AppModel.Phase
        let animated: Bool
    }
}

#Preview {
    MenuBarView()
        .environment(AppModel(autoStart: false))
}
