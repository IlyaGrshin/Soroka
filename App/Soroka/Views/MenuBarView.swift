import SorokaAudio
import SorokaInput
import SwiftUI

/// Menu bar window: dictation status, the last dictation, quick toggles, call recording and navigation.
struct MenuBarView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StatusHeader(phase: model.phase)
            if let summary = ModelPreparation.shared.summary {
                ModelPreparationBadge(summary: summary)
            } else if model.phase == .starting, let since = model.startingSince {
                StartingLine(since: since)
            }
            if model.phase == .needsSetup {
                SetupSummary()
            } else if !model.lastText.isEmpty {
                LastDictation(text: model.lastText, latencyMs: model.lastLatencyMs)
            }
            Divider()
            CallSection()
            Divider()
            QuickToggles()
            Divider()
            HStack(spacing: 8) {
                Button("Звонки", systemImage: "text.bubble") { open("calls") }
                Button("Настройки", systemImage: "gearshape") { openSettings(); NSApp.activate() }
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
                Spacer()
                Button("Выйти", systemImage: "power") { NSApplication.shared.terminate(nil) }
                    .labelStyle(.iconOnly)
                    .keyboardShortcut("q")
                    .help("Выйти из \(AppInfo.name)")
            }
            .buttonStyle(.glass)
        }
        .padding(16)
        .frame(width: 330)
    }

    private func open(_ id: String) {
        openWindow(id: id)
        NSApp.activate()
    }
}

/// App status: an animated symbol in a tinted circle, the phase and the hint.
struct StatusHeader: View {
    let phase: AppModel.Phase

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: phase.symbol)
                .font(.title2)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(phase.tint)
                .symbolEffect(.variableColor.iterative.dimInactiveLayers, options: .repeating, isActive: phase == .listening)
                .symbolEffect(.pulse, options: .repeating, isActive: phase == .processing || phase == .starting)
                .contentTransition(.symbolEffect(.replace))
                .frame(width: 40, height: 40)
                .background(phase.tint.opacity(0.15), in: .circle)
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text(AppInfo.name).font(.headline)
                    #if DEBUG
                    Text(verbatim: "Dev")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 6).padding(.vertical, 1)
                        .background(.orange.opacity(0.2), in: .capsule)
                        .foregroundStyle(.orange)
                    #endif
                }
                Text(phase.title)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .contentTransition(.opacity)
            }
            Spacer(minLength: 0)
        }
        .animation(.smooth, value: phase)
        .accessibilityElement(children: .combine)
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
        case .failed(let message): String(localized: "Ошибка: \(message)", comment: "Dictation status")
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

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Последняя диктовка").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Spacer()
                Button("Скопировать", systemImage: "doc.on.doc") { TurnView.copy(text) }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Скопировать текст")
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

/// Settings used often enough to flip from the menu.
struct QuickToggles: View {
    @Environment(AppModel.self) private var model
    @Environment(CallController.self) private var calls

    var body: some View {
        @Bindable var model = model
        @Bindable var calls = calls
        VStack(alignment: .leading, spacing: 8) {
            toggle("Убирать слова-паразиты", "text.badge.minus", isOn: $model.removeFillers)
            toggle("Показывать субтитры", "captions.bubble", isOn: CaptionsSetting.binding(calls))
            toggle("Записывать звонки автоматически", "record.circle", isOn: $calls.autoStart)
        }
    }

    private func toggle(_ title: LocalizedStringKey, _ symbol: String, isOn: Binding<Bool>) -> some View {
        MenuToggle(title: title, symbol: symbol, isOn: isOn)
    }
}

/// A switch row: icon and title on the left, the switch at the trailing edge.
struct MenuToggle: View {
    let title: LocalizedStringKey
    let symbol: String
    @Binding var isOn: Bool

    var body: some View {
        Toggle(isOn: $isOn) {
            HStack(spacing: 8) {
                Image(systemName: symbol)
                    .foregroundStyle(.secondary)
                    .frame(width: 20)
                Text(title)
                Spacer(minLength: 8)
            }
        }
        .toggleStyle(.switch)
        .controlSize(.small)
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
            .buttonStyle(.glassProminent)
            .padding(.top, 4)
        }
        .onAppear { model.refreshPermissions() }
    }

    private var missing: [String] {
        var items: [String] = []
        if !model.micGranted { items.append(String(localized: "Микрофон")) }
        if model.dictationKey.needsInputMonitoring, !model.inputMonitoringGranted { items.append(String(localized: "Мониторинг ввода для Fn")) }
        if !model.accessibilityGranted { items.append(String(localized: "Универсальный доступ")) }
        if !model.hasDictationModel { items.append(String(localized: "Модели не установлены")) }
        return items
    }
}

/// Call recording controls in the menu bar window.
struct CallSection: View {
    @Environment(CallController.self) private var calls

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Звонок").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            switch calls.phase {
            case .idle, .failed:
                if let call = calls.detected {
                    let name = NSRunningApplication(processIdentifier: call.pid)?.localizedName ?? call.bundleID
                    Button {
                        Task { await calls.start(call) }
                    } label: {
                        Label("Записать звонок · \(name)", systemImage: "record.circle")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.glassProminent)
                    .tint(.red)
                    .controlSize(.large)
                } else if let since = calls.startingSince {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small).frame(width: 20)
                        Text("Готовлю распознавание…")
                        Spacer()
                        ElapsedText(since: since).foregroundStyle(.secondary)
                    }
                } else {
                    HStack(spacing: 8) {
                        Image(systemName: "phone.badge.waveform").frame(width: 20)
                        Text("Звонок не обнаружен")
                        Spacer()
                    }
                    .foregroundStyle(.secondary)
                    // Anything that plays audio (a video, a webinar in the browser…): live captions only, or a recording.
                    HStack {
                        Menu("Субтитры к…", systemImage: "captions.bubble") {
                            let apps = Self.captureCandidates()
                            if apps.isEmpty { Text("Нет подходящих приложений") }
                            ForEach(apps, id: \.app) { item in
                                Button(Self.menuTitle(item)) {
                                    let app = item.app
                                    Task { await calls.startCaptions(app) }
                                }
                            }
                        }
                        Menu("Записать…", systemImage: "record.circle") {
                            let apps = Self.captureCandidates()
                            if apps.isEmpty { Text("Нет подходящих приложений") }
                            ForEach(apps, id: \.app) { item in
                                Button(Self.menuTitle(item)) {
                                    let app = item.app
                                    Task { await calls.start(app) }
                                }
                            }
                        }
                    }
                    .menuStyle(.button)
                    .buttonStyle(.glass)
                }
                if case .failed(let message) = calls.phase {
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption).foregroundStyle(.red).lineLimit(3)
                }
            case .recording(let app):
                HStack(spacing: 8) {
                    Image(systemName: "record.circle.fill")
                        .foregroundStyle(.red)
                        .symbolEffect(.pulse, options: .repeating)
                        .frame(width: 20)
                    VStack(alignment: .leading, spacing: 1) {
                        HStack(spacing: 6) {
                            Text("Идёт запись")
                            ElapsedText(since: calls.startedAt).foregroundStyle(.secondary)
                        }
                        Text(app).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Стоп", systemImage: "stop.fill") { Task { await calls.stop() } }
                        .buttonStyle(.glassProminent)
                        .tint(.red)
                }
                if calls.systemAudioSilent { SystemAudioSilentNotice() }
                if calls.captionsEnabled { CaptionsClickThroughToggle() }
            case .captioning(let app):
                HStack(spacing: 8) {
                    Image(systemName: "captions.bubble.fill").foregroundStyle(.tint).frame(width: 20)
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Субтитры")
                        Text("\(app) · без записи").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Стоп", systemImage: "stop.fill") { Task { await calls.stopCaptions() } }
                        .buttonStyle(.glass)
                }
                if calls.systemAudioSilent { SystemAudioSilentNotice() }
                CaptionsClickThroughToggle()
            case .processing:
                if let status = calls.postCall {
                    PostCallProgressView(status: status, compact: true)
                } else {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small).frame(width: 20)
                        Text("Обрабатываю звонок…")
                    }
                }
            }
        }
    }
}

/// The app channel has stayed silent: most likely system audio recording is not allowed.
struct SystemAudioSilentNotice: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Soroka не слышит звук приложения", systemImage: "speaker.slash.fill")
                .font(.callout.weight(.semibold))
                .foregroundStyle(.orange)
            Text("Если в приложении уже говорят, разрешите Soroka запись системного звука и начните запись заново.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Открыть Системные настройки") { SystemSettingsPane.systemAudio.open() }
                .controlSize(.small)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.orange.opacity(0.12), in: .rect(cornerRadius: 12))
    }
}

/// The recognizer is loading but nothing is visibly being prepared (warm load, engine restart): elapsed time.
struct StartingLine: View {
    let since: Date
    @State private var shown = false

    var body: some View {
        ZStack {
            if shown {
                HStack(spacing: 6) {
                    Image(systemName: "hourglass").foregroundStyle(.secondary).frame(width: 20)
                    Text("Загружаю распознавание…")
                    Spacer()
                    ElapsedText(since: since).foregroundStyle(.secondary)
                }
                .font(.callout)
                .transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity)
        // Warm loads take a fraction of a second: show the line only if it lasts.
        .task {
            try? await Task.sleep(for: .seconds(1))
            withAnimation(.easeOut(duration: 0.2)) { shown = true }
        }
    }
}

/// Lets the captions panel be moved and resized while a call is recorded.
struct CaptionsClickThroughToggle: View {
    @AppStorage(SettingsKey.captionsClickThrough) private var clickThrough = true

    var body: some View {
        MenuToggle(title: "Перемещать субтитры", symbol: "arrow.up.and.down.and.arrow.left.and.right",
                   isOn: Binding(get: { !clickThrough }, set: { clickThrough = !$0 }))
    }
}

/// Menu bar icon: the dictation state. The status item shows a static snapshot of the label (symbol effects do not
/// run there), so listening and recognizing step the symbol's variable value instead.
struct MenuBarIcon: View {
    let phase: AppModel.Phase
    /// `AppModel.menuBarSymbol`.
    let symbol: String
    @State private var tick = 0

    private var animated: Bool { phase == .listening || phase == .processing }

    /// Listening: the waveform bars fill up and back; recognizing: the dots fill one by one.
    private var value: Double? {
        switch phase {
        case .listening: [0.25, 0.5, 0.75, 1, 0.75, 0.5][tick % 6]
        case .processing: [0.34, 0.67, 1][tick % 3]
        default: nil
        }
    }

    var body: some View {
        Image(systemName: symbol, variableValue: value)
            .task(id: phase) {
                tick = 0
                guard animated else { return }
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(phase == .listening ? 140 : 280))
                    tick += 1
                }
            }
            .accessibilityLabel("\(AppInfo.name): \(phase.title)")
    }
}

#Preview {
    MenuBarView()
        .environment(AppModel(autoStart: false))
        .environment(CallController())
}

extension CallSection {
    /// "Safari", or "Safari · сейчас тихо" for an app that plays nothing at the moment.
    static func menuTitle(_ item: (app: CallDetector.ActiveCall, playing: Bool)) -> String {
        let name = appName(item.app)
        return item.playing ? name : String(localized: "\(name) · сейчас тихо", comment: "Capture menu item: the app is silent right now")
    }

    static func appName(_ app: CallDetector.ActiveCall) -> String {
        NSRunningApplication(processIdentifier: app.pid)?.localizedName
            ?? NSWorkspace.shared.urlForApplication(withBundleIdentifier: app.bundleID).map { FileManager.default.displayName(atPath: $0.path) }
            ?? app.bundleID
    }
}

extension CallSection {
    /// Apps to caption or record: those playing audio now, then running browsers and call apps that are silent at
    /// the moment (a paused video still has to be selectable — the tap starts capturing as soon as sound plays).
    static func captureCandidates() -> [(app: CallDetector.ActiveCall, playing: Bool)] {
        let playing = CallDetector.playingApps()
        var seen = Set(playing.map(\.bundleID))
        var result = playing.map { (app: $0, playing: true) }
        let me = Bundle.main.bundleIdentifier
        for running in NSWorkspace.shared.runningApplications where running.activationPolicy == .regular {
            guard let id = running.bundleIdentifier, id != me,
                  CallDetector.isBrowser(id) || CallDetector.knownApps.contains(where: { id.hasPrefix($0) }) else { continue }
            let key = CallDetector.browsers.first { id.hasPrefix($0) } ?? id
            guard seen.insert(key).inserted else { continue }
            result.append((app: CallDetector.ActiveCall(bundleID: key, pid: running.processIdentifier), playing: false))
        }
        return result
    }
}
