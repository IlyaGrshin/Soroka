import AppKit
import SorokaInput
import SorokaText
import SwiftUI

/// Settings window (⌘,): one page for everyday use (plan.md «Простые настройки»), in the onboarding's look (its width,
/// sky background and cells, roomier rows) and sized to fit without scrolling. Everything else (model choice, live
/// insertion, the microphone between dictations, Smart Turn, every call setting for now, storage, models,
/// diagnostics, beta updates) is in `DeveloperSettingsView`, opened from the bottom in Soroka Dev only.
struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @Environment(CallController.self) private var calls
    @Environment(\.openWindow) private var openWindow
    @AppStorage(SettingsKey.punctuation) private var punctuation = SettingsKey.Default.punctuation
    @AppStorage(SettingsKey.capitalization) private var capitalization = SettingsKey.Default.capitalization
    @AppStorage(SettingsKey.duckOutput) private var duckOutput = SettingsKey.Default.duckOutput
    @AppStorage(SettingsKey.micPreferBuiltIn) private var micPreferBuiltIn = SettingsKey.Default.micPreferBuiltIn
    @Bindable private var telemetry = Telemetry.shared
    @Bindable private var micChoice = MicChoice.shared
    private let launchAtLogin = LaunchAtLogin.shared
    private let updates = Updates.shared
    /// The page is scrolled down: the app bar gets its blur and hairline (at the top it is just the title on the sky).
    @State private var scrolled = false

    var body: some View {
        @Bindable var model = model
        @Bindable var calls = calls
        VStack(alignment: .leading, spacing: 22) {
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
                        ForEach(DictationKey.allCases) { Text($0.caption).tag($0) }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                if model.dictationKey.needsInputMonitoring, !model.fnKeyDoesNothing {
                    SettingsDivider()
                    SettingsRow("Нажатие клавиши 🌐: «действие не требуется»") {
                        Button("Открыть") { SystemSettingsPane.keyboard.open() }.glassButtonStyle(prominent: false)
                        if Permissions.fnKeyUsage == nil {
                            Button("Уже выбрано") { model.confirmFnKeyDoesNothing() }.glassButtonStyle(prominent: false)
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
                SettingsDivider()
                SettingsToggle("Приглушать звук во время диктовки", isOn: $duckOutput)
                SettingsDivider()
                SettingsRow("Микрофон") {
                    Picker("Микрофон", selection: $micChoice.chosen) {
                        Text("Автоматически").tag(MicChoice.Mic?.none)
                        Divider()
                        ForEach(micChoice.connected) { Text(verbatim: $0.name).tag(Optional($0)) }
                        if let chosen = micChoice.chosen, !micChoice.chosenIsConnected {
                            Text("\(chosen.name) (не подключён)").tag(Optional(chosen))
                        }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                if micChoice.chosen == nil {
                    SettingsDivider()
                    SettingsToggle("Встроенный микрофон, если подключены наушники", isOn: $micPreferBuiltIn)
                        .onChange(of: micPreferBuiltIn) { model.applyMicPreference() }
                }
            }
            if Features.calls {
                SettingsGroup("Звонки") {
                    SettingsToggle("Показывать субтитры", isOn: $calls.captionsEnabled)
                    SettingsDivider()
                    SettingsToggle("Записывать звонки автоматически", isOn: $calls.autoStart)
                }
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
        .environment(\.choiceCellMetrics, SettingsRowMetrics.cells)
        .frame(width: OnboardingLayout.column)
        .padding(.top, 14)
        .padding(.bottom, 20)
        .frame(maxWidth: .infinity)
        .wrappedInScroll() // scrolling is fine here (unlike onboarding)
        .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y + $0.contentInsets.top > 1 } action: { _, now in
            scrolled = now
        }
        // App bar: the title on the traffic-light row; the page scrolls under its blur.
        .safeAreaInset(edge: .top, spacing: 0) {
            Text("Настройки")
                .font(OnboardingFont.heading)
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .background(.ultraThinMaterial.opacity(scrolled ? 1 : 0))
                .overlay(alignment: .bottom) { Divider().opacity(scrolled ? 0.6 : 0) }
        }
        // the onboarding's night sky and white text.
        .environment(\.colorScheme, .dark)
        .background { OnboardingBackground() }
        .ignoresSafeArea(.container, edges: .top)
        .frame(width: OnboardingLayout.window.width, height: SettingsRowMetrics.windowHeight - OnboardingLayout.titlebar)
        .toolbar(removing: .title)
        .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        #if DEBUG
        .task {
            // `-debugOpenDevSettings 1` (with `-debugOpenSettings 1`): also open the developer window, for checks.
            if UserDefaults.standard.bool(forKey: SettingsKey.debugOpenDevSettings) { open("developer-settings") }
        }
        #endif
        // Grants made in System Settings show up while Settings is open.
        .task { await model.pollSetup { LaunchAtLogin.shared.refresh() } }
        // Microphones connected or disconnected while it is open.
        .onAppear { micChoice.watch() }
        .onDisappear { micChoice.stopWatchingDevices() }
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
        VStack(alignment: .leading, spacing: 8) {
            if let title {
                Text(title).font(OnboardingFont.heading).padding(.leading, SettingsRowMetrics.cells.inset)
            }
            ChoiceCellGroup { content }
        }
    }
}

/// Settings rows are roomier than the onboarding's lists (the window has room to scroll).
private enum SettingsRowMetrics {
    static let cells = ChoiceCellMetrics(height: 42, inset: 14)
    /// Taller than the onboarding's 600: the page fits without scrolling (a missing permission row may scroll).
    static let windowHeight: CGFloat = Features.calls ? 850 : 720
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
        .padding(.horizontal, SettingsRowMetrics.cells.inset)
        .padding(.vertical, 4) // a title wrapped to two lines
        .frame(minHeight: SettingsRowMetrics.cells.height)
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
    var body: some View { Divider().padding(.leading, SettingsRowMetrics.cells.inset) }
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

#Preview("Настройки") {
    SettingsView()
        .environment(AppModel(autoStart: false))
        .environment(CallController())
}

private extension View {
    func wrappedInScroll() -> some View {
        ScrollView { self }.scrollBounceBehavior(.basedOnSize).defaultScrollAnchor(.top)
    }
}
