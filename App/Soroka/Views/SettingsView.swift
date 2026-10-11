import AppKit
import SorokaCalls
import SorokaInput
import SorokaMetrics
import SorokaText
import SwiftUI

/// Settings window (⌘,): one page for everyday use (plan.md «Простые настройки»), in the onboarding's look (the same
/// window size, sky background and cells) and sized to fit without scrolling. Everything else (model choice, live
/// insertion, the microphone between dictations, Smart Turn, every call setting for now, storage, models,
/// diagnostics, beta updates) is in `DeveloperSettingsView`, opened from the bottom in Soroka Dev only.
struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow
    @AppStorage(SettingsKey.fnKeyConfirmed) private var fnKeyConfirmed = false
    @AppStorage(SettingsKey.punctuation) private var punctuation = true
    @AppStorage(SettingsKey.capitalization) private var capitalization = true
    @Bindable private var telemetry = Telemetry.shared
    private let launchAtLogin = LaunchAtLogin.shared
    private let updates = Updates.shared

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 18) {
            if let missing = missingPermission {
                SettingsGroup {
                    SettingsRow(missing.title) {
                        Button("Разрешить", action: missing.allow).glassButtonStyle(prominent: false)
                    }
                }
            }
            SettingsGroup("Диктовка") {
                SettingsRow("Клавиша") {
                    Picker("Клавиша", selection: $model.dictationKey) {
                        ForEach(DictationKey.allCases) { Text(SettingsView.keyName($0)).tag($0) }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                if model.dictationKey.needsInputMonitoring, !model.fnKeyDoesNothing {
                    SettingsDivider()
                    SettingsRow("Нажатие клавиши 🌐: «действие не требуется»") {
                        Button("Открыть") { SystemSettingsPane.keyboard.open() }.glassButtonStyle(prominent: false)
                        if Permissions.fnKeyUsage == nil {
                            Button("Уже выбрано") { fnKeyConfirmed = true; model.refreshSetup() }.glassButtonStyle(prominent: false)
                        }
                    }
                }
                SettingsDivider()
                SettingsToggle("Открывать при входе в систему", isOn: Binding(
                    get: { launchAtLogin.isOn }, set: { launchAtLogin.set($0) }))
                if launchAtLogin.needsApproval {
                    SettingsRow("Разрешите Soroka в разделе «Объекты входа и расширения»") {
                        Button("Открыть") { launchAtLogin.openLoginItemsSettings() }.glassButtonStyle(prominent: false)
                    }
                }
                SettingsDivider()
                SettingsToggle("Убирать «эээ» и слова-паразиты", isOn: $model.removeFillers)
                SettingsDivider()
                SettingsToggle("Ставить знаки препинания", isOn: $punctuation)
                SettingsDivider()
                SettingsToggle("Начинать с заглавной буквы", isOn: $capitalization)
            }
            SettingsGroup("Языки") {
                SettingsLanguages()
            }
            SettingsGroup("Ещё") {
                SettingsRow("Словарь") {
                    Button("Открыть…") { open("vocabulary") }
                        .glassButtonStyle(prominent: false)
                        .focusable(false) // no initial focus here: the page would open scrolled to it
                }
                SettingsDivider()
                SettingsToggle("Отправлять технические метрики", isOn: Binding(
                    get: { telemetry.consent == .granted }, set: { telemetry.choose($0) }))
                    .disabled(!telemetry.isAvailable && telemetry.consent != .granted)
            }
            HStack(spacing: 12) {
                Text(verbatim: "\(AppInfo.name) \(AppInfo.version)").onboardingSecondary()
                Button("Проверить обновления") { updates.checkForUpdates() }
                    .buttonStyle(.link)
                    .disabled(!updates.isAvailable)
                Spacer()
                #if DEBUG
                Button(String("Для разработчиков…")) { open("developer-settings") }.buttonStyle(.link)
                #endif
            }
            .font(OnboardingFont.detail)
        }
        .tint(.white) // no blue on the sky
        .frame(width: OnboardingLayout.column)
        .padding(.top, 14)
        .padding(.bottom, 20)
        .frame(maxWidth: .infinity)
        .wrappedInScroll() // scrolling is fine here (unlike onboarding)
        // App bar: the title on the traffic-light row; the page scrolls under its blur.
        .safeAreaInset(edge: .top, spacing: 0) {
            Text("Настройки")
                .font(OnboardingFont.heading)
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .background(.ultraThinMaterial)
                .overlay(alignment: .bottom) { Divider().opacity(0.6) }
        }
        // the onboarding's night sky and white text.
        .environment(\.colorScheme, .dark)
        .background { OnboardingBackground() }
        .ignoresSafeArea(.container, edges: .top)
        .frame(width: OnboardingLayout.window.width, height: OnboardingLayout.window.height - OnboardingLayout.titlebar)
        .toolbar(removing: .title)
        .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        #if DEBUG
        .task {
            // `-debugOpenDevSettings 1` (with `-debugOpenSettings 1`): also open the developer window, for checks.
            if UserDefaults.standard.bool(forKey: "debugOpenDevSettings") { open("developer-settings") }
        }
        #endif
        .task {
            // Grants made in System Settings show up while Settings is open.
            while !Task.isCancelled {
                model.refreshSetup()
                LaunchAtLogin.shared.refresh()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    /// The first permission dictation lacks (one row at the top; the others follow once it's granted).
    private var missingPermission: (title: LocalizedStringKey, allow: () -> Void)? {
        if !model.micGranted { return ("Нужен доступ к микрофону", { Task { await model.requestMicrophone() } }) }
        if !model.accessibilityGranted { return ("Нужен Универсальный доступ", { model.requestAccessibility() }) }
        if model.dictationKey.needsInputMonitoring, !model.inputMonitoringGranted {
            return ("Нужен Мониторинг ввода", { model.requestInputMonitoring() })
        }
        return nil
    }

    static func keyName(_ key: DictationKey) -> String {
        switch key {
        case .fn: "Fn"
        case .rightOption: String(localized: "Правый ⌥", comment: "Dictation key caption under the key cap")
        case .rightCommand: String(localized: "Правый ⌘", comment: "Dictation key caption under the key cap")
        }
    }

    private func open(_ id: String) {
        openWindow(id: id)
        NSApp.activate()
    }
}

/// A titled group of cells, as the onboarding's lists.
private struct SettingsGroup<Content: View>: View {
    var title: LocalizedStringKey?
    @ViewBuilder var content: Content

    init(_ title: LocalizedStringKey? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let title {
                Text(title).font(OnboardingFont.heading).padding(.leading, 12)
            }
            ChoiceCellGroup { content }
        }
    }
}

private struct SettingsRow<Trailing: View>: View {
    let title: LocalizedStringKey
    @ViewBuilder var trailing: Trailing

    init(_ title: LocalizedStringKey, @ViewBuilder trailing: () -> Trailing) {
        self.title = title
        self.trailing = trailing()
    }

    var body: some View {
        HStack(spacing: 8) {
            Text(title).font(OnboardingFont.text)
            Spacer(minLength: 8)
            trailing.controlSize(.small)
        }
        .padding(.horizontal, 12)
        .frame(minHeight: 34)
    }
}

private struct SettingsToggle: View {
    let title: LocalizedStringKey
    @Binding var isOn: Bool

    init(_ title: LocalizedStringKey, isOn: Binding<Bool>) {
        self.title = title
        _isOn = isOn
    }

    var body: some View {
        SettingsRow(title) {
            Toggle(title, isOn: $isOn).labelsHidden().toggleStyle(.switch).tint(.green)
        }
    }
}

private struct SettingsDivider: View {
    var body: some View { Divider().padding(.leading, 12) }
}

/// The languages as onboarding cells: ticking one downloads it right away; unticking never deletes here (that is in
/// the developer settings → Модели).
private struct SettingsLanguages: View {
    var delivery = ModelDelivery.shared

    var body: some View {
        ForEach(Array(delivery.languagePacks.enumerated()), id: \.element.id) { index, pack in
            if index > 0 { SettingsDivider() }
            let code = pack.languages.first ?? pack.id
            let selected = !Set(pack.languages).isDisjoint(with: delivery.selection)
            ChoiceCell(leading: LanguageTilesSection.flag(code), title: LanguageTilesSection.endonym(code), selected: selected) {
                if selected { delivery.selection.subtract(pack.languages) } else { delivery.selection.formUnion(pack.languages) }
                LanguageTilesSection.startIfNeeded(delivery)
            }
            .disabled(delivery.isRunning)
        }
        .task { await delivery.refresh() }
    }
}

/// Soroka Dev: the full settings (the tabs the window had before the simple page), in their own window.
struct DeveloperSettingsView: View {
    private enum Page: String, CaseIterable, Identifiable {
        case dictation, vocabulary, calls, storage, models, diagnostics, about
        var id: String { rawValue }

        var title: String {
            switch self {
            case .dictation: "Диктовка"
            case .vocabulary: "Словарь"
            case .calls: "Звонки"
            case .storage: "Хранилище"
            case .models: "Модели"
            case .diagnostics: "Диагностика"
            case .about: "О программе"
            }
        }

        var symbol: String {
            switch self {
            case .dictation: "waveform"
            case .vocabulary: "character.book.closed"
            case .calls: "phone"
            case .storage: "internaldrive"
            case .models: "shippingbox"
            case .diagnostics: "gauge.with.dots.needle.33percent"
            case .about: "info.circle"
            }
        }
    }

    @State private var page = Page.dictation

    /// Dev-only (not localized): tabs as a segmented control across the top, as the old Settings toolbar.
    var body: some View {
        Group {
            switch page {
            case .dictation: DictationSettings()
            case .vocabulary: VocabularyView()
            case .calls: CallSettings()
            case .storage: StorageSettings()
            case .models: ModelSettings()
            case .diagnostics: DiagnosticsSettings()
            case .about: AboutSettings()
            }
        }
        .frame(width: 640, height: 520)
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker(String("Раздел"), selection: $page) {
                    ForEach(Page.allCases) { page in
                        Label(page.title, systemImage: page.symbol).tag(page)
                    }
                }
                .pickerStyle(.segmented)
                .labelStyle(.iconOnly)
            }
        }
        .navigationTitle(page.title)
    }
}

// MARK: - Диктовка

struct DictationSettings: View {
    @Environment(AppModel.self) private var model
    @AppStorage(SettingsKey.dictationEngine) private var engine = DictationEngineChoice.auto.rawValue
    @AppStorage(SettingsKey.turnDetection) private var turnDetection = false
    @AppStorage(SettingsKey.liveInsertion) private var liveInsertion = true
    @AppStorage(SettingsKey.turnThreshold) private var turnThreshold = 0.7
    @AppStorage(SettingsKey.micKeepWarm) private var micKeepWarm = MicKeepWarm.off.rawValue
    @AppStorage(SettingsKey.fnKeyConfirmed) private var fnKeyConfirmed = false
    private let smartTurnInstalled = ModelLocator.smartTurn() != nil

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                Picker("Модель", selection: $engine) {
                    ForEach(DictationEngineChoice.allCases) { choice in
                        Text(choice.isInstalled ? choice.title
                             : String(localized: "\(choice.title) (не установлена)", comment: "Model picker item that is not installed"))
                            .tag(choice.rawValue)
                            .disabled(!choice.isInstalled)
                    }
                }
                LabeledContent("Состояние") {
                    DictationStatus(phase: model.phase)
                }
            } header: {
                Text("Распознавание")
            } footer: {
                Text("\((DictationEngineChoice(rawValue: engine) ?? .auto).detail). После смены модели распознавание перезапускается за несколько секунд.")
            }
            .onChange(of: engine) { Task { await model.restartEngine() } }

            Section {
                Toggle("Убирать «эээ» и слова-паразиты", isOn: $model.removeFillers)
                Toggle("Вставлять текст во время речи", isOn: $liveInsertion)
            } header: {
                Text("Текст")
            } footer: {
                Text("Устоявшиеся слова попадают в поле примерно через 0,5\u{00A0}с, не дожидаясь паузы. Итоговый текст не меняется. В приложениях без поддержки Универсального доступа (например, на Electron) текст вставляется реже и крупными кусками.")
            }

            Section {
                Picker("Между диктовками", selection: $micKeepWarm) {
                    ForEach(MicKeepWarm.allCases) { Text($0.title).tag($0.rawValue) }
                }
                .onChange(of: micKeepWarm) { model.applyMicKeepWarm() }
            } header: {
                Text("Микрофон")
            } footer: {
                Text("По умолчанию микрофон выключается сразу после диктовки. Если оставить его включённым, запись начинается мгновенно и не теряет слово, сказанное чуть раньше нажатия клавиши. Всё это время macOS показывает индикатор записи.")
            }

            Section {
                Toggle("Определять конец фразы по смыслу (Smart Turn)", isOn: $turnDetection)
                    .disabled(!smartTurnInstalled)
                    .onChange(of: turnDetection) { Task { await model.restartEngine() } }
                if turnDetection {
                    LabeledContent("Порог") {
                        HStack {
                            Slider(value: $turnThreshold, in: 0.4...0.95, step: 0.05) {
                                Text("Порог")
                            } minimumValueLabel: {
                                Text("Раньше")
                            } maximumValueLabel: {
                                Text("Позже")
                            }
                            .labelsHidden()
                            Text(turnThreshold, format: .number.precision(.fractionLength(2)))
                                .numericValue(Int((turnThreshold * 100).rounded())).frame(width: 36, alignment: .trailing)
                        }
                    }
                }
            } header: {
                Text("Конец фразы")
            } footer: {
                Text(smartTurnInstalled
                     ? "Фраза вставляется сразу, как только по интонации понятно, что она закончена, а не после паузы. Чем выше порог, тем реже фраза обрывается раньше времени."
                     : "Модель Smart Turn не установлена. Скачайте модели в разделе «Модели».")
            }

            DictationKeySections(fnKeyConfirmed: $fnKeyConfirmed)

            Section {
                LabeledContent {
                    SetupStatusLabel(state: model.micGranted ? .done : .missing,
                                     localized: model.micGranted ? "Разрешено" : "Не разрешено")
                } label: {
                    Text("Микрофон")
                    Text(PermissionCopy.microphone)
                }
                if !model.micGranted {
                    Button("Открыть Системные настройки") { Task { await model.requestMicrophone() } }
                }
                LabeledContent {
                    SetupStatusLabel(state: model.accessibilityGranted ? .done : .missing,
                                     localized: model.accessibilityGranted ? "Разрешено" : "Не разрешено")
                } label: {
                    Text("Универсальный доступ")
                    Text(PermissionCopy.accessibility(model.dictationKey))
                }
                if !model.accessibilityGranted {
                    Button("Открыть Системные настройки") { model.requestAccessibility() }
                }
            } header: {
                Text("Разрешения")
            }
        }
        .formStyle(.grouped)
        .task {
            // Grants made in System Settings show up while this tab is open.
            while !Task.isCancelled {
                model.refreshSetup()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }
}

// MARK: - Словарь

/// Terms to boost in recognition and replacements for recognized text.
struct VocabularyView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var vocabulary = model.vocabulary
        Form {
            Section {
                TextEditor(text: $vocabulary.terms).font(.body.monospaced()).frame(minHeight: 100)
            } header: {
                Text("Имена и термины")
            } footer: {
                Text("По одному на строку, как они пишутся по-русски: Мкртчян, Гитлаб, Сбербанк. Распознавание будет выбирать их чаще.")
            }
            Section {
                TextEditor(text: $vocabulary.replacementsText).font(.body.monospaced()).frame(minHeight: 80)
            } header: {
                Text("Замены")
            } footer: {
                Text("По одной на строку в виде «как распознаётся → как вставить»: ютуб → YouTube, джира → Jira.")
            }
            BuiltinVocabularySection(vocabulary: vocabulary)
            Section {
                Toggle("Имена и термины из поля, в которое диктуете", isOn: $vocabulary.useFieldText)
                Toggle("Учиться на ваших исправлениях", isOn: $vocabulary.learnsFromCorrections)
            } header: {
                Text("Автоматически")
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Активно фраз: \(vocabulary.activeCount) (обновляется при нажатии клавиши диктовки).")
                    if !vocabulary.rejected.isEmpty {
                        Text("Модель не может записать: \(vocabulary.rejected.prefix(10).joined(separator: ", ")). Для слов на латинице добавьте замену.")
                    }
                    if !DictationEngineChoice.usesRNNT {
                        Text("Имена и термины учитывает только модель GigaAM v3 RNN-T. Замены работают всегда.")
                    }
                }
            }
            if vocabulary.learnsFromCorrections || !vocabulary.learned.learned.isEmpty {
                LearnedVocabularySection(vocabulary: vocabulary)
            }
            #if DEBUG
            CorrectionDiagnosticsSection(diagnostics: model.correctionDiagnostics, vocabulary: vocabulary)
            #endif
        }
        .formStyle(.grouped)
    }
}

#if DEBUG
/// Dev builds: why the last dictations did or didn't teach the vocabulary (codes only, in memory; no text).
private struct CorrectionDiagnosticsSection: View {
    let diagnostics: CorrectionDiagnostics
    let vocabulary: Vocabulary

    var body: some View {
        Section {
            LabeledContent {
                Text(verbatim: "\(vocabulary.learned.candidates.count)")
            } label: {
                Text(verbatim: "Pending candidates (seen once)")
            }
            LabeledContent {
                Text(verbatim: diagnostics.waiting ?? "—")
            } label: {
                Text(verbatim: "Waiting for corrections")
            }
            if diagnostics.entries.isEmpty {
                Text(verbatim: "No read-backs yet: dictate into a field, fix a word, press the dictation key again.")
                    .foregroundStyle(.secondary)
            }
            ForEach(diagnostics.entries) { entry in
                HStack(alignment: .firstTextBaseline) {
                    Text(entry.date, format: .dateTime.hour().minute().second()).monospacedDigit().foregroundStyle(.secondary)
                    Text(verbatim: entry.result.code).font(.body.monospaced())
                    Spacer()
                    Text(verbatim: Self.details(entry)).foregroundStyle(.secondary)
                }
            }
        } header: {
            Text(verbatim: "Read-back diagnostics (Dev)")
        }
    }

    private static func details(_ entry: CorrectionDiagnostics.Entry) -> String {
        var parts = [entry.app ?? "?"]
        if let viaPasteboard = entry.viaPasteboard { parts.append(viaPasteboard ? "⌘V" : "AX") }
        if let trigger = entry.trigger { parts.append(trigger.rawValue) }
        return parts.joined(separator: " · ")
    }
}
#endif

/// The built-in design/development vocabulary (`BuiltinVocabulary`): one switch, and the read-only list with a
/// checkbox per entry. Nothing here goes into the user's own lists.
private struct BuiltinVocabularySection: View {
    @Bindable var vocabulary: Vocabulary

    var body: some View {
        Section {
            Toggle("Словарь для дизайна и разработки", isOn: $vocabulary.usesBuiltin)
            if vocabulary.usesBuiltin {
                DisclosureGroup {
                    ForEach(BuiltinVocabulary.entries) { entry in
                        row(entry.id, "\(entry.spoken.joined(separator: ", ")) → \(entry.written)")
                    }
                } label: {
                    Text("Замены: \(BuiltinVocabulary.entries.count)")
                }
                DisclosureGroup {
                    ForEach(BuiltinVocabulary.terms, id: \.self) { term in
                        row(term, term)
                    }
                } label: {
                    Text("Термины: \(BuiltinVocabulary.terms.count)")
                }
            }
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text("""
                    Названия сервисов и сокращения вставляются латиницей: «в фигме» → «в Figma», «эй пи ай» → «API». \
                    Профессиональные слова вроде «деплой» и «вайрфрейм» распознаются точнее.
                    """)
                Text("Снимите флажок, чтобы слово не менялось и не подсказывалось. Ваши замены и термины важнее встроенных.")
            }
        }
    }

    private func row(_ id: String, _ text: String) -> some View {
        Toggle(isOn: Binding(get: { vocabulary.isBuiltinEnabled(id) },
                             set: { vocabulary.setBuiltin(id, enabled: $0) })) {
            Text(verbatim: text).font(.body.monospaced())
        }
        .toggleStyle(.checkbox)
    }
}

/// Pairs added from the user's corrections (`Vocabulary.learn`), each with a remove button that also blocks it.
private struct LearnedVocabularySection: View {
    let vocabulary: Vocabulary

    var body: some View {
        Section {
            if vocabulary.learned.learned.isEmpty {
                Text("Пока ничего не добавлено.").foregroundStyle(.secondary)
            }
            ForEach(vocabulary.learned.learned.reversed(), id: \.pair.id) { entry in
                HStack {
                    if let replacement = entry.pair.replacement {
                        Text(verbatim: "\(replacement.from) → \(replacement.to)").font(.body.monospaced())
                    } else {
                        Text(verbatim: entry.pair.to).font(.body.monospaced())
                    }
                    Spacer()
                    Button {
                        vocabulary.removeLearned(entry.pair)
                    } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.borderless)
                    .help("Удалить и больше не добавлять")
                    .accessibilityLabel("Удалить")
                }
            }
        } header: {
            Text("Добавлено автоматически")
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text("Если вы дважды исправите одно и то же слово после диктовки, оно появится здесь.")
                Text("Удалённые пары не добавляются снова. Хранятся только сами слова и только на этом Mac.")
            }
        }
    }
}

// MARK: - Звонки

struct CallSettings: View {
    @Environment(CallController.self) private var calls
    @AppStorage(SettingsKey.captionsLanguage) private var captionsLanguage = "auto"
    @AppStorage(SettingsKey.captionsClickThrough) private var captionsClickThrough = true
    @AppStorage(SettingsKey.captionsTextSize) private var captionsTextSize = CaptionsTextSize.medium.rawValue
    private var delivery = ModelDelivery.shared

    /// English captions without the English pack: macOS 26+ falls back to the system recognizer, macOS 15 has none.
    private var needsEnglishPack: Bool {
        guard #unavailable(macOS 26) else { return false }
        return captionsLanguage == "en" && !delivery.isInstalled("en")
    }

    var body: some View {
        @Bindable var calls = calls
        Form {
            Section {
                Toggle("Записывать звонки автоматически", isOn: $calls.autoStart)
            } footer: {
                Text("Запись начинается, когда приложение звонка (Zoom, Телемост, Meet в браузере и другие) включает микрофон, и заканчивается через 15\u{00A0}секунд после звонка. Сохраняется только текст.")
            }
            Section {
                Toggle("Показывать субтитры", isOn: CaptionsSetting.binding(calls))
                Picker("Язык субтитров", selection: $captionsLanguage) {
                    Text("Авто").tag("auto")
                    Text("Русский").tag("ru")
                    Text("Английский").tag("en")
                }
                .pickerStyle(.segmented)
                .disabled(!calls.captionsEnabled)
                Picker("Размер текста", selection: $captionsTextSize) {
                    ForEach(CaptionsTextSize.allCases) { Text($0.title).tag($0.rawValue) }
                }
                .disabled(!calls.captionsEnabled)
                Toggle("Пропускать клики сквозь субтитры", isOn: $captionsClickThrough)
                    .disabled(!calls.captionsEnabled)
            } header: {
                Text("Субтитры")
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    if needsEnglishPack {
                        Text("Для английских субтитров скачайте английский язык в разделе «Модели».")
                    }
                    Text("«Авто» определяет язык по первым секундам речи и заново для каждого нового собеседника. Язык применяется со следующего звонка. Чтобы передвинуть или растянуть панель субтитров, выключите «Пропускать клики сквозь субтитры». Положение и размер панели сохранятся.")
                }
            }
            SystemAudioSection()
        }
        .formStyle(.grouped)
    }
}

/// System audio recording: status as far as Soroka knows it (macOS reports none), a request and System Settings.
struct SystemAudioSection: View {
    @AppStorage(SettingsKey.systemAudioRequested) private var requested = false
    @AppStorage(SettingsKey.systemAudioConfirmed) private var confirmed = false
    @AppStorage(SettingsKey.systemAudioSilent) private var silent = false

    var body: some View {
        // The @AppStorage flags re-render the row when a capture learns the answer.
        let status: Permissions.SystemAudio = silent ? .silent : confirmed ? .granted : requested ? .requested : .notRequested
        Section {
            LabeledContent {
                SetupStatusLabel(state: status.state, text: status.text)
            } label: {
                Text("Запись системного звука")
                Text(PermissionCopy.systemAudio)
            }
            if !requested {
                Button("Запросить доступ") { Task { await SystemAudioAccess.request() } }
            }
            Button("Открыть Системные настройки") { SystemSettingsPane.systemAudio.open() }
        } header: {
            Text("Разрешения")
        } footer: {
            switch status {
            case .silent:
                Text("Последняя запись прошла без звука приложения. Откройте **Системные настройки** → **Конфиденциальность и безопасность** → **Запись экрана и системного звука** и включите Soroka в списке «Только запись системного звука».")
            case .granted:
                Text("Последняя запись получила звук приложения.")
            case .requested, .notRequested:
                Text("macOS не сообщает приложениям, выдан ли этот доступ. Soroka узнаёт это по первой записи: если звука нет, здесь появится подсказка.")
            }
        }
    }
}

/// `CallController.captionsEnabled` is in-memory; the setting is persisted here and applied at launch.
enum CaptionsSetting {
    @MainActor static func binding(_ calls: CallController) -> Binding<Bool> {
        Binding {
            calls.captionsEnabled
        } set: {
            calls.captionsEnabled = $0
            UserDefaults.standard.set($0, forKey: SettingsKey.captionsEnabled)
        }
    }
}

// MARK: - Хранилище

struct StorageSettings: View {
    @Environment(CallController.self) private var calls
    @State private var usage: (count: Int, bytes: Int64)?
    @State private var confirmingDelete = false
    @State private var deleteError: String?

    private var busy: Bool {
        switch calls.phase {
        case .recording, .processing: true
        case .idle, .failed, .captioning: false
        }
    }

    var body: some View {
        Form {
            Section {
                LabeledContent("Папка") {
                    Text(calls.store.directory.path(percentEncoded: false))
                        .lineLimit(1).truncationMode(.middle)
                        .textSelection(.enabled)
                        .foregroundStyle(.secondary)
                }
                LabeledContent("Звонков") { Text(usage.map { "\($0.count)" } ?? "—").numericValue(usage?.count) }
                LabeledContent("Занимают") { Text(usage.map { $0.bytes.fileSize } ?? "—").numericValue(usage?.bytes.fileSize) }
                Button("Показать в Finder", systemImage: "folder") { Finder.reveal(calls.store.directory) }
            } header: {
                Text("Расшифровки звонков")
            } footer: {
                Text("Хранится только текст расшифровок (сжатый), без звука. Поисковый индекс лежит в той же папке.")
            }
            Section {
                Button("Удалить все звонки…", role: .destructive) { confirmingDelete = true }
                    .disabled(busy || usage?.count == 0)  // swiftlint:disable:this empty_count - tuple (count, bytes), not a collection
            } footer: {
                if busy { Text("Дождитесь окончания записи звонка.") }
                if let deleteError { Text(deleteError).foregroundStyle(.red) }
            }
        }
        .formStyle(.grouped)
        .task(id: calls.transcripts.count) { refresh() }
        .confirmationDialog("Удалить все расшифровки звонков?", isPresented: $confirmingDelete) {
            Button("Удалить \(usage?.count ?? 0) звонков", role: .destructive) { deleteAll() }
        } message: {
            Text("Это действие нельзя отменить.")
        }
    }

    private func refresh() {
        usage = calls.store.usage()
    }

    private func deleteAll() {
        do {
            try calls.store.deleteAll()
            try calls.index?.removeAll()
            deleteError = nil
        } catch {
            deleteError = String(localized: "Не удалось удалить звонки. \(error.localizedDescription)")
        }
        calls.reload()
        calls.search("")
        refresh()
    }
}

// MARK: - Модели

struct ModelSettings: View {
    @Environment(AppModel.self) private var model
    @State private var refresh = 0

    var body: some View {
        Form {
            LanguagePacksSection(showsManagement: true)
            ModelPreparationSection(dictationWorks: model.dictationWorks, title: "Подготовка для этого Mac")
            ModelPacksSection(refreshID: refresh)
            #if DEBUG
            PackUpdateDevSection()
            #endif
            Section {
                ModelsLocationRow()
                Button("Проверить снова", systemImage: "arrow.clockwise") {
                    refresh += 1
                    model.refreshSetup()
                }
            } header: {
                Text("Расположение")
            } footer: {
                Text("Для разработки путь можно переопределить переменной окружения SOROKA_MODELS.")
            }
        }
        .formStyle(.grouped)
    }
}

// MARK: - Диагностика

/// Active model per task from the routing table under the current conditions (power, heat, memory).
struct RoutingSection: View {
    private let status = RoutingStatus.shared

    var body: some View {
        Section {
            LabeledContent("Условия", value: status.conditionsText)
            ForEach(status.routes) { item in
                LabeledContent(item.task.title + (item.language == .auto ? "" : " · " + item.language.rawValue.uppercased())) {
                    Text(item.route?.label ?? String(localized: "не установлена", comment: "Model status"))
                        .foregroundStyle(item.route == nil ? .secondary : .primary)
                        .help(item.route?.evidence?.summary ?? "")
                }
            }
        } header: {
            Text("Маршрутизация моделей")
        } footer: {
            Text("Для каждой задачи Soroka берёт модель из таблицы замеров (routing.json): самую быструю из тех, чей WER хуже лучшего не более чем на 0,5\u{00A0}п.\u{00A0}п. На батарее, при перегреве или нехватке памяти действует отдельный столбец таблицы. Модель диктовки меняется только между диктовками.")
        }
    }
}

/// Local-only latency metrics (P50/P95) for the current session, against the perf budgets.
struct DiagnosticsSettings: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section {
                LabeledContent("Модель диктовки", value: model.modelDescription)
                LabeledContent("Последняя диктовка") {
                    if let ms = model.lastLatencyMs {
                        Text(ms.millisecondsText).numericValue(Int(ms))
                    } else {
                        Text("—")
                    }
                }
            } header: {
                Text("Распознавание")
            }
            RoutingSection()
            Section {
                if model.metrics.isEmpty {
                    ContentUnavailableView("Замеров пока нет", systemImage: "gauge.with.dots.needle.0percent",
                                           description: Text("Продиктуйте что-нибудь, и здесь появятся задержки каждого этапа."))
                }
                ForEach(model.metrics.keys.map(MetricKey.init).sorted(), id: \.self) { key in
                    if let summary = model.metrics[key.raw] { MetricRow(key: key, summary: summary) }
                }
                if !model.metrics.isEmpty {
                    HStack {
                        Spacer()
                        Button("Скопировать") { PerfSnapshotSharing.copy() }
                        Button("Экспортировать…") { PerfSnapshotSharing.export() }
                    }
                }
            } header: {
                Text("Задержки за этот запуск")
            } footer: {
                Text("P50: медиана, P95: 95-й перцентиль. Красным отмечены значения выше бюджета. Замеры остаются на этом Mac: экспорт сохраняет только числа, без текста и звука.")
            }
            #if DEBUG
            DevToolsSettingsSection()
            #endif
        }
        .formStyle(.grouped)
        .onAppear { model.metrics = PerfRecorder.shared.snapshot() }
    }
}

struct MetricRow: View {
    let key: MetricKey
    let summary: LatencyHistogram.Summary

    private var budget: Budget? { Metric(rawValue: key.raw).flatMap { PerfBudgets.all[$0] } }

    var body: some View {
        LabeledContent {
            switch key.unit {
            case .share:
                let percent = Double(summary.hits) / Double(max(summary.count, 1))
                Text("\(summary.hits) из \(summary.count) · \(percent.formatted(.percent.precision(.fractionLength(0))))",
                     comment: "Share metric, e.g. «4 из 4 · 100 %»")
                    .numericValue(summary.hits)
            case .events:
                Text(summary.count.formatted()).numericValue(summary.count)
            default:
                HStack(spacing: 12) {
                    value("P50", summary.p50, over: budget.map { summary.p50 > $0.p50 } ?? false)
                    value("P95", summary.p95, over: budget.map { summary.p95 > $0.p95 } ?? false)
                }
            }
        } label: {
            Text(MetricLabels.title(key))
            if let variant = key.variant { Text(verbatim: variant).lineLimit(1).truncationMode(.middle) }
            if key.unit != .events {
                Text(budget.map { String(localized: "n = \(summary.count) · бюджет P95 \(format($0.p95, digits: 0))") } ?? "n = \(summary.count)")
                    .numericValue(summary.count)
            }
        }
        .help(key.raw)
    }

    private func value(_ name: String, _ v: Double, over: Bool) -> some View {
        HStack(spacing: 4) {
            Text(name).foregroundStyle(.secondary)
            Text(format(v, digits: key.unit == .count ? 0 : 1))
                .foregroundStyle(over ? .red : .primary)
                .numericValue((v * 10).rounded())
        }
    }

    /// In the UI language: «12,5 мс», «1,2 с», «38,0×» (a factor), a plain number for counts.
    private func format(_ v: Double, digits: Int) -> String {
        let number = FloatingPointFormatStyle<Double>.number.precision(.fractionLength(digits))
        let style = Measurement<UnitDuration>.FormatStyle(width: .abbreviated, usage: .asProvided, numberFormatStyle: number)
        return switch key.unit {
        case .milliseconds: Measurement(value: v, unit: UnitDuration.milliseconds).formatted(style)
        case .seconds: Measurement(value: v, unit: UnitDuration.seconds).formatted(style)
        case .ratio: v.formatted(number) + "×"
        case .count, .share, .events: v.formatted(number)
        }
    }
}

// MARK: - О программе

struct AboutSettings: View {
    private var version: String { AppInfo.version }

    var body: some View {
        Form {
            Section {
                HStack(spacing: 14) {
                    Image(nsImage: NSApp.applicationIconImage)
                        .resizable().frame(width: 64, height: 64)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(AppInfo.name).font(.title2.weight(.semibold))
                        Text("Версия \(version)").foregroundStyle(.secondary)
                        Text("Диктовка и расшифровка звонков на этом Mac").foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)
            }
            UpdatesSection()
            Section("Конфиденциальность") {
                Label("Soroka никуда не отправляет ни звук, ни текст. В сеть она выходит за моделями и обновлениями, а технические метрики отправляет, только если вы это разрешили.", systemImage: "network.slash")
                Label("Все модели распознавания работают на этом Mac: на Neural Engine, CPU и GPU.", systemImage: "cpu")
                Label("Звук не сохраняется. От звонков остаётся только текст расшифровки. Удалить его можно в разделе «Хранилище».", systemImage: "waveform.slash")
                Label("Словарь и настройки хранятся только на этом Mac.", systemImage: "lock")
            }
            TelemetrySection()
        }
        .formStyle(.grouped)
    }
}

/// Sparkle: automatic daily checks, the beta channel and a manual check.
struct UpdatesSection: View {
    @Bindable private var updates = Updates.shared

    var body: some View {
        Section {
            Toggle("Проверять обновления автоматически", isOn: $updates.automaticallyChecks)
            Toggle("Бета-версии", isOn: $updates.beta)
            Button("Проверить обновления…") { updates.checkForUpdates() }
                .disabled(!updates.isAvailable)
        } header: {
            Text("Обновления")
        } footer: {
            if let reason = updates.unavailableReason {
                Text(reason)
            } else {
                Text("Раз в день Soroka проверяет, есть ли новая версия, и предлагает установить её. Бета-версии выходят раньше, но могут работать нестабильно.")
            }
        }
    }
}

#Preview("Настройки") {
    SettingsView()
        .environment(AppModel(autoStart: false))
        .environment(CallController())
}

#Preview("Для разработчиков") {
    DeveloperSettingsView()
        .environment(AppModel(autoStart: false))
        .environment(CallController())
}

#Preview("Диктовка") {
    DictationSettings()
        .environment(AppModel(autoStart: false))
        .frame(width: 600, height: 500)
}

#Preview("Звонки") {
    CallSettings()
        .environment(CallController())
        .frame(width: 600, height: 500)
}

#Preview("Хранилище") {
    StorageSettings()
        .environment(CallController())
        .frame(width: 600, height: 500)
}

#Preview("Диагностика") {
    DiagnosticsSettings()
        .environment(AppModel(autoStart: false))
        .frame(width: 600, height: 500)
}

#Preview("О программе") {
    AboutSettings()
        .frame(width: 600, height: 500)
}

private extension View {
    func wrappedInScroll() -> some View {
        ScrollView { self }.scrollBounceBehavior(.basedOnSize).defaultScrollAnchor(.top)
    }
}
