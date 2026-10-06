import AppKit
import SwiftUI

enum OnboardingStep: Int, CaseIterable, Identifiable {
    case welcome, microphone, inputMonitoring, accessibility, systemAudio, fnKey, languages, tryIt

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .welcome: "Добро пожаловать"
        case .microphone: "Микрофон"
        case .inputMonitoring: "Клавиша Fn"
        case .accessibility: "Вставка текста"
        case .systemAudio: "Звук звонков"
        case .fnKey: "Клавиша 🌐"
        case .languages: "Языки"
        case .tryIt: "Попробуйте"
        }
    }

    var symbol: String {
        switch self {
        case .welcome: "waveform"
        case .microphone: "mic"
        case .inputMonitoring: "keyboard"
        case .accessibility: "character.cursor.ibeam"
        case .systemAudio: "speaker.wave.2"
        case .fnKey: "globe"
        case .languages: "character.bubble"
        case .tryIt: "text.bubble"
        }
    }
}

/// First-run setup: what Soroka does, permissions with live status, the 🌐 key setting, models and a test field.
/// Shown on launch until completed and whenever required setup goes missing.
struct OnboardingView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismissWindow) private var dismissWindow
    @State private var step: OnboardingStep?
    @AppStorage(SettingsKey.onboardingCompleted) private var completed = false
    @AppStorage(SettingsKey.systemAudioRequested) private var systemAudioRequested = false
    @AppStorage(SettingsKey.systemAudioConfirmed) private var systemAudioConfirmed = false
    @AppStorage(SettingsKey.fnKeyConfirmed) private var fnKeyConfirmed = false

    /// Starts on the first unfinished required step when re-opened after setup went missing.
    init(initialStep: OnboardingStep? = nil) {
        _step = State(initialValue: initialStep)
    }

    var body: some View {
        HStack(spacing: 0) {
            List(OnboardingStep.allCases, selection: $step) { item in
                Label {
                    HStack {
                        Text(item.title)
                        Spacer()
                        if let state = state(of: item), state != .optional {
                            Image(systemName: state.symbol).foregroundStyle(state.color)
                                .accessibilityLabel(state == .done ? "готово" : "требуется")
                        }
                    }
                } icon: {
                    Image(systemName: item.symbol)
                }
                .tag(item)
            }
            .listStyle(.sidebar)
            .frame(width: 210)
            Divider()
            let current = step ?? .welcome
            VStack(spacing: 0) {
                OnboardingPage(step: current) {
                    content(for: current)
                }
                .id(current)
                navigation(current)
            }
        }
        .frame(width: 780, height: 540)
        .task {
            if step == nil { step = completed ? firstUnfinishedStep : .welcome }
            while !Task.isCancelled {
                model.refreshSetup()
                try? await Task.sleep(for: .seconds(1))
            }
        }
        // A menu-bar app has no Dock icon; show one while setup is open so the window is easy to find.
        .onAppear {
            NSApp.setActivationPolicy(.regular)
            NSApp.activate()
            // The window exists only after this pass; make it key so it has focus, not just visible.
            Task { @MainActor in
                NSApp.windows.first { $0.identifier?.rawValue.hasPrefix("onboarding") == true }?.makeKeyAndOrderFront(nil)
            }
        }
        .onDisappear { NSApp.setActivationPolicy(.accessory) }
    }

    private var firstUnfinishedStep: OnboardingStep {
        OnboardingStep.allCases.first { state(of: $0) == .missing } ?? .tryIt
    }

    private func state(of step: OnboardingStep) -> SetupState? {
        switch step {
        case .welcome, .tryIt: nil
        case .microphone: model.micGranted ? .done : .missing
        case .inputMonitoring: model.inputMonitoringGranted ? .done : .missing
        case .accessibility: model.accessibilityGranted ? .done : .missing
        case .systemAudio: systemAudioConfirmed ? .done : .optional
        case .fnKey: model.fnKeyDoesNothing ? .done : .missing
        case .languages: model.hasDictationModel ? .done : .missing
        }
    }

    private func navigation(_ current: OnboardingStep) -> some View {
        HStack {
            if let previous = OnboardingStep(rawValue: current.rawValue - 1) {
                Button("Назад") { step = previous }
                    .keyboardShortcut(.cancelAction)
            }
            Spacer()
            if let next = OnboardingStep(rawValue: current.rawValue + 1) {
                Button(current == .welcome ? "Начать" : "Продолжить") { step = next }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
            } else {
                Button("Готово") {
                    completed = true
                    dismissWindow(id: "onboarding")
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
        }
        .controlSize(.large)
        .padding(.horizontal, 24)
        .padding(.vertical, 16)
    }

    @ViewBuilder
    private func content(for step: OnboardingStep) -> some View {
        switch step {
        case .welcome:
            OnboardingPageText("Удерживайте Fn и говорите — текст появится в любом поле, пока вы говорите. Soroka также расшифровывает звонки и показывает живые субтитры.")
            Form {
                Section {
                    feature("waveform", "Диктовка", "По-русски и по-английски, в любом приложении")
                    feature("phone", "Звонки", "Расшифровка по ролям, поиск и экспорт")
                    feature("lock", "Всё остаётся на этом Mac", "Распознавание работает локально, без сети. Звук не сохраняется.")
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)
            .scrollDisabled(true)

        case .microphone:
            OnboardingPageText("Soroka слушает микрофон только пока вы держите Fn или идёт запись звонка. Звук обрабатывается на этом Mac и не сохраняется.")
            Form {
                Section {
                    LabeledContent("Доступ к микрофону") {
                        SetupStatusLabel(state: model.micGranted ? .done : .missing, text: micText)
                    }
                    if !model.micGranted {
                        Button(model.micStatus == .notDetermined ? "Разрешить доступ" : "Открыть Системные настройки") {
                            Task { await model.requestMicrophone() }
                        }
                    }
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)

        case .inputMonitoring:
            OnboardingPageText("Чтобы заметить нажатие Fn в любом приложении, нужен «Мониторинг ввода». Soroka реагирует только на клавишу Fn и не записывает, что вы печатаете.")
            Form {
                Section {
                    LabeledContent("Мониторинг ввода") {
                        SetupStatusLabel(state: model.inputMonitoringGranted ? .done : .missing,
                                         text: model.inputMonitoringGranted ? "Разрешено" : "Не разрешено")
                    }
                    if !model.inputMonitoringGranted {
                        Button("Разрешить…") { model.requestInputMonitoring() }
                        Button("Открыть Системные настройки") { SystemSettingsPane.inputMonitoring.open() }
                    }
                } footer: {
                    if !model.inputMonitoringGranted {
                        HStack {
                            Text("Включили Soroka в списке, а статус не меняется? Перезапустите приложение.")
                            Spacer()
                            Button("Перезапустить") { model.relaunch() }.controlSize(.small)
                        }
                    }
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)

        case .accessibility:
            OnboardingPageText("Универсальный доступ нужен, чтобы вставлять распознанный текст туда, где стоит курсор, и учитывать соседний текст (пробелы, заглавные буквы, имена из поля).")
            Form {
                Section {
                    LabeledContent("Универсальный доступ") {
                        SetupStatusLabel(state: model.accessibilityGranted ? .done : .missing,
                                         text: model.accessibilityGranted ? "Разрешено" : "Не разрешено")
                    }
                    if !model.accessibilityGranted {
                        Button("Разрешить…") { model.requestAccessibility() }
                        Button("Открыть Системные настройки") { SystemSettingsPane.accessibility.open() }
                    }
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)

        case .systemAudio:
            OnboardingPageText("Необязательно. Для расшифровки звонков Soroka записывает звук приложения звонка (Zoom, Телемост, браузер) — так слышно собеседников. Для диктовки это не нужно.")
            Form {
                Section {
                    LabeledContent("Запись системного звука") {
                        SetupStatusLabel(state: systemAudioConfirmed ? .done : systemAudioRequested ? .unknown : .optional,
                                         text: systemAudioConfirmed ? "Разрешено" : systemAudioRequested ? "Запрошено" : "Не запрашивалось")
                    }
                    if !systemAudioConfirmed {
                        Button("Запросить доступ") { Task { await model.requestSystemAudio() } }
                        Button("Открыть Системные настройки") { SystemSettingsPane.systemAudio.open() }
                        Button("Я разрешил доступ") { systemAudioConfirmed = true }
                    }
                } footer: {
                    Text("macOS не сообщает приложениям, выдан ли этот доступ. Проверить можно в Системных настройках → Конфиденциальность и безопасность → Запись экрана и системного звука → «Только запись системного звука». Если не дать доступ сейчас, macOS спросит при первой записи звонка.")
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)

        case .fnKey:
            OnboardingPageText("Иначе при удержании Fn macOS будет открывать панель эмодзи, переключать язык или включать свою диктовку.")
            Form {
                Section {
                    LabeledContent("Нажатие клавиши 🌐") {
                        SetupStatusLabel(state: model.fnKeyDoesNothing ? .done : .missing,
                                         text: model.fnKeyDoesNothing ? "Ничего не делать" : "Нужно «Ничего не делать»")
                    }
                    Button("Открыть настройки клавиатуры") { SystemSettingsPane.keyboard.open() }
                    // macOS 27 drops the preference key for "Do Nothing", so it can't always be read back.
                    if !model.fnKeyDoesNothing, Permissions.fnKeyUsage == nil {
                        Button("Я выбрал «Ничего не делать»") { fnKeyConfirmed = true; model.refreshSetup() }
                    }
                } footer: {
                    Text("Системные настройки → Клавиатура → «Нажатие клавиши 🌐» → «Ничего не делать».")
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)

        case .languages:
            OnboardingPageText("Выберите языки, на которых будете диктовать и созваниваться. Модели скачиваются один раз и дальше работают на этом Mac без сети.")
            LanguagesStep()

        case .tryIt:
            TryItStep()
        }
    }

    private var micText: String {
        switch model.micStatus {
        case .granted: "Разрешено"
        case .notDetermined: "Не запрашивалось"
        case .denied: "Запрещено"
        }
    }

    private func feature(_ symbol: String, _ title: String, _ detail: String) -> some View {
        Label {
            Text(title)
            Text(detail)
        } icon: {
            Image(systemName: symbol).foregroundStyle(.tint)
        }
    }
}

/// Large symbol + title header with the step's content below.
struct OnboardingPage<Content: View>: View {
    let step: OnboardingStep
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                if step == .welcome {
                    Image(nsImage: NSApp.applicationIconImage)
                        .resizable()
                        .frame(width: 52, height: 52)
                } else {
                    Image(systemName: step.symbol)
                        .font(.system(size: 30))
                        .symbolRenderingMode(.hierarchical)
                        .foregroundStyle(.tint)
                        .frame(width: 40)
                }
                Text(step == .welcome ? "Soroka" : step.title)
                    .font(.largeTitle.weight(.semibold))
            }
            .padding(.horizontal, 20)
            content
        }
        .padding(.top, 24)
        .padding(.horizontal, 4)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

/// Body copy under the step title.
struct OnboardingPageText: View {
    let text: String
    init(_ text: String) { self.text = text }

    var body: some View {
        Text(text)
            .font(.title3)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.bottom, 4)
            .padding(.horizontal, 20) // aligned with the grouped form below
    }
}

private struct LanguagesStep: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            LanguagePacksSection()
            ModelPreparationSection(dictationWorks: model.dictationWorks)
        }
        .formStyle(.grouped)
        .contentMargins(.horizontal, 0, for: .scrollContent)
    }
}

private struct TryItStep: View {
    @Environment(AppModel.self) private var model
    @FocusState private var focused: Bool

    var body: some View {
        @Bindable var model = model
        OnboardingPageText("Нажмите в поле, удерживайте Fn и скажите что-нибудь. Текст появится, пока вы говорите; отпустите Fn, чтобы закончить.")
        TextEditor(text: $model.tryItText)
            .font(.title3)
            .focused($focused)
            .scrollContentBackground(.hidden)
            .padding(10)
            .background(.background.secondary, in: .rect(cornerRadius: 12))
            .overlay(alignment: .topLeading) {
                if model.tryItText.isEmpty {
                    Text("Например: «Привет, это проверка диктовки»")
                        .font(.title3).foregroundStyle(.tertiary)
                        .padding(.horizontal, 15).padding(.vertical, 10)
                        .allowsHitTesting(false)
                }
            }
            .frame(minHeight: 140)
            .padding(.horizontal, 20)
        HStack {
            DictationStatus(phase: model.phase)
            Spacer()
            if let summary = ModelPreparation.shared.summary, model.phase != .starting {
                // Dictation already works (CPU bridge); the faster Neural Engine models are still being prepared.
                ModelPreparationBadge(summary: summary).frame(maxWidth: 280)
            }
            if !model.tryItText.isEmpty {
                Button("Очистить") { model.tryItText = "" }.controlSize(.small)
            }
        }
        .padding(.horizontal, 20)
        .onAppear {
            model.tryItActive = true
            focused = true
        }
        .onDisappear { model.tryItActive = false }
    }
}

/// One-line dictation state for the "try it" step.
struct DictationStatus: View {
    let phase: AppModel.Phase

    var body: some View {
        switch phase {
        case .ready: SetupStatusLabel(state: .done, text: "Готово — удерживайте Fn")
        case .listening: Label("Слушаю…", systemImage: "waveform").symbolEffect(.variableColor.iterative).foregroundStyle(.red)
        case .processing: Label("Распознаю…", systemImage: "ellipsis")
        case .starting:
            Label {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Готовлю модели для этого Mac…")
                    if let summary = ModelPreparation.shared.summary {
                        PreparationETAText(remaining: summary.remaining, overdue: summary.overdue)
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text("В первый раз — до пары минут; диктовка заработает раньше").font(.caption).foregroundStyle(.secondary)
                    }
                }
            } icon: { ProgressView().controlSize(.small) }
        case .needsSetup: SetupStatusLabel(state: .missing, text: "Настройка не завершена")
        case .failed(let message): SetupStatusLabel(state: .missing, text: message).lineLimit(2)
        }
    }
}

#Preview("Добро пожаловать") {
    OnboardingView(initialStep: .welcome)
        .environment(AppModel(autoStart: false))
}

#Preview("Микрофон") {
    OnboardingView(initialStep: .microphone)
        .environment(AppModel(autoStart: false))
}

#Preview("Звук звонков") {
    OnboardingView(initialStep: .systemAudio)
        .environment(AppModel(autoStart: false))
}

#Preview("Языки") {
    OnboardingView(initialStep: .languages)
        .environment(AppModel(autoStart: false))
}

#Preview("Попробуйте") {
    OnboardingView(initialStep: .tryIt)
        .environment(AppModel(autoStart: false))
}
