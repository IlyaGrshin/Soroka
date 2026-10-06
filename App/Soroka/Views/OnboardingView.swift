import AppKit
import SorokaInput
import SwiftUI

enum OnboardingStep: Int, CaseIterable, Identifiable {
    // System audio is not here: Soroka asks for it when captions or a call recording first start.
    case welcome, microphone, dictationKey, accessibility, languages, tryIt

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .welcome: String(localized: "Добро пожаловать", comment: "Onboarding step")
        case .microphone: String(localized: "Микрофон", comment: "Onboarding step")
        case .dictationKey: String(localized: "Клавиша диктовки", comment: "Onboarding step")
        case .accessibility: String(localized: "Вставка текста", comment: "Onboarding step")
        case .languages: String(localized: "Языки", comment: "Onboarding step")
        case .tryIt: String(localized: "Попробуйте", comment: "Onboarding step")
        }
    }

    var symbol: String {
        switch self {
        case .welcome: "waveform"
        case .microphone: "mic"
        case .dictationKey: "keyboard"
        case .accessibility: "character.cursor.ibeam"
        case .languages: "character.bubble"
        case .tryIt: "text.bubble"
        }
    }
}

/// First-run setup: what Soroka does, the dictation key (Fn: Input Monitoring and the 🌐 setting), permissions with
/// live status, models and a test field. Shown on launch until completed and whenever required setup goes missing.
struct OnboardingView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismissWindow) private var dismissWindow
    @State private var step: OnboardingStep?
    /// Direction of the last step change: pages slide in from the side they come from.
    @State private var forward = true
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage(SettingsKey.onboardingCompleted) private var completed = false
    @AppStorage(SettingsKey.fnKeyConfirmed) private var fnKeyConfirmed = false

    /// Starts on the first unfinished required step when re-opened after setup went missing.
    init(initialStep: OnboardingStep? = nil) {
        _step = State(initialValue: initialStep)
    }

    var body: some View {
        HStack(spacing: 0) {
            List(OnboardingStep.allCases, selection: Binding(get: { step }, set: { if let new = $0 { go(to: new) } })) { item in
                Label {
                    HStack {
                        Text(item.title)
                        Spacer()
                        if let state = state(of: item), state != .optional {
                            Image(systemName: state.symbol).foregroundStyle(state.color)
                                .contentTransition(.symbolEffect(.replace))
                                .accessibilityLabel(state == .done ? Text("готово") : Text("требуется"))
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
                .transition(pageTransition)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipped()
                navigation(current)
            }
        }
        .animation(.smooth(duration: 0.3), value: states)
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

    /// Sidebar status icons: a grant shows up with a cross-fade, not a cut.
    private var states: [SetupState?] { OnboardingStep.allCases.map(state(of:)) }

    private var pageTransition: AnyTransition {
        guard !reduceMotion else { return .opacity }
        return .asymmetric(insertion: .move(edge: forward ? .trailing : .leading).combined(with: .opacity),
                           removal: .move(edge: forward ? .leading : .trailing).combined(with: .opacity))
    }

    private func go(to new: OnboardingStep) {
        let current = step ?? .welcome
        guard new != current else { return }
        let animation: Animation = reduceMotion ? .easeOut(duration: 0.2) : .smooth(duration: 0.3)
        let isForward = new.rawValue > current.rawValue
        if isForward == forward {
            withAnimation(animation) { step = new }
            return
        }
        // The leaving page takes its transition from its last render: show the new direction first, then move.
        forward = isForward
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(10))
            withAnimation(animation) { step = new }
        }
    }

    private var firstUnfinishedStep: OnboardingStep {
        OnboardingStep.allCases.first { state(of: $0) == .missing } ?? .tryIt
    }

    private func state(of step: OnboardingStep) -> SetupState? {
        switch step {
        case .welcome, .tryIt: nil
        case .microphone: model.micGranted ? .done : .missing
        case .dictationKey:
            !model.dictationKey.needsInputMonitoring || (model.inputMonitoringGranted && model.fnKeyDoesNothing) ? .done : .missing
        case .accessibility: model.accessibilityGranted ? .done : .missing
        case .languages: model.hasDictationModel ? .done : .missing
        }
    }

    private func navigation(_ current: OnboardingStep) -> some View {
        HStack {
            if let previous = OnboardingStep(rawValue: current.rawValue - 1) {
                // ⌘[ like Back in Finder and Safari; Esc no longer pages back by accident.
                Button("Назад") { go(to: previous) }
                    .keyboardShortcut("[", modifiers: .command)
                    .help("Назад (⌘[)")
            }
            Spacer()
            if let next = OnboardingStep(rawValue: current.rawValue + 1) {
                Button(current == .welcome ? "Начать" : "Продолжить") { go(to: next) }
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
            OnboardingPageText("Удерживайте клавишу и говорите: текст появляется в любом поле по ходу речи. Ещё Soroka расшифровывает звонки и показывает субтитры.")
            Form {
                Section {
                    feature("waveform", "Диктовка", "По-русски и по-английски, в любом приложении")
                    feature("phone", "Звонки", "Расшифровка по участникам, поиск и экспорт")
                    feature("lock", "Всё остаётся на этом Mac", "Распознавание работает без сети. Звук не сохраняется.")
                    feature("hand.raised", "Только нужные разрешения",
                            "Для диктовки нужны микрофон и Универсальный доступ, для клавиши Fn ещё «Мониторинг ввода». Доступ к звуку звонков Soroka запросит при первой записи.")
                }
            }
            .formStyle(.grouped)
            .contentMargins(.horizontal, 0, for: .scrollContent)
            .scrollDisabled(true)

        case .microphone:
            OnboardingPageText(text: PermissionCopy.microphone)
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

        case .dictationKey:
            DictationKeyStep(fnKeyConfirmed: $fnKeyConfirmed)

        case .accessibility:
            OnboardingPageText(text: PermissionCopy.accessibility(model.dictationKey))
            Form {
                Section {
                    LabeledContent("Универсальный доступ") {
                        SetupStatusLabel(state: model.accessibilityGranted ? .done : .missing,
                                         localized: model.accessibilityGranted ? "Разрешено" : "Не разрешено")
                    }
                    if !model.accessibilityGranted {
                        Button("Разрешить…") { model.requestAccessibility() }
                        Button("Открыть Системные настройки") { SystemSettingsPane.accessibility.open() }
                    }
                } footer: {
                    Text("Откройте **Системные настройки** → **Конфиденциальность и безопасность** → **Универсальный доступ** и включите Soroka.")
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
        case .granted: String(localized: "Разрешено", comment: "Permission status")
        case .notDetermined: String(localized: "Не запрашивалось", comment: "Permission status")
        case .denied: String(localized: "Запрещено", comment: "Permission status")
        }
    }

    private func feature(_ symbol: String, _ title: LocalizedStringKey, _ detail: LocalizedStringKey) -> some View {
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
                Text(step == .welcome ? AppInfo.name : step.title)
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
    init(_ text: LocalizedStringResource) { self.text = String(localized: text) }
    /// An already localized string.
    init(text: String) { self.text = text }

    var body: some View {
        Text(text)
            .font(.title3)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.bottom, 4)
            .padding(.horizontal, 20) // aligned with the grouped form below
    }
}

/// The key choice; Fn adds Input Monitoring and the 🌐 setting.
private struct DictationKeyStep: View {
    @Binding var fnKeyConfirmed: Bool

    var body: some View {
        OnboardingPageText("Выберите клавишу, которую будете удерживать во время диктовки. Изменить её можно в настройках.")
        Form {
            DictationKeySections(fnKeyConfirmed: $fnKeyConfirmed)
        }
        .formStyle(.grouped)
        .contentMargins(.horizontal, 0, for: .scrollContent)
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
        let key = model.dictationKey.name
        OnboardingPageText("Нажмите в поле, удерживайте \(key) и скажите что-нибудь. Текст появится, пока вы говорите. Отпустите \(key), чтобы закончить.")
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
    @AppStorage(SettingsKey.dictationKey) private var key = DictationKey.fn.rawValue

    var body: some View {
        switch phase {
        case .ready: SetupStatusLabel(state: .done, localized: "Готово, удерживайте \((DictationKey(rawValue: key) ?? .fn).name)")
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
                        Text("Первый раз это занимает до 2\u{00A0}минут. Диктовка заработает раньше.").font(.caption).foregroundStyle(.secondary)
                    }
                }
            } icon: { ProgressView().controlSize(.small) }
        case .needsSetup: SetupStatusLabel(state: .missing, localized: "Настройка не завершена")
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

#Preview("Клавиша диктовки") {
    OnboardingView(initialStep: .dictationKey)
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
