import AppKit
import SorokaCore
import SorokaDelivery
import SorokaInput
import SorokaText
import SwiftUI

/// Settings window (⌘,): one page for everyday use (the owner's decision, 2026-10-10), in the onboarding's look (its
/// width, sky background and cells, roomier rows) and sized to fit without scrolling. Everything else (model choice,
/// live insertion, the microphone between dictations, Smart Turn, every call setting for now, storage, models,
/// diagnostics, beta updates) is in `DeveloperSettingsView`, opened from the bottom in Soroka Dev only.
struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow
    @AppStorage(SettingsKey.punctuation) private var punctuation = SettingsKey.Default.punctuation
    @AppStorage(SettingsKey.capitalization) private var capitalization = SettingsKey.Default.capitalization
    @AppStorage(SettingsKey.duckOutput) private var duckOutput = SettingsKey.Default.duckOutput
    @AppStorage(SettingsKey.voiceCommands) private var voiceCommands = SettingsKey.Default.voiceCommands
    @AppStorage(SettingsKey.hideMenuBarIcon) private var hideMenuBarIcon = SettingsKey.Default.hideMenuBarIcon
    @Bindable private var telemetry = Telemetry.shared
    @Bindable private var micChoice = MicChoice.shared
    private let launchAtLogin = LaunchAtLogin.shared
    private let updates = Updates.shared
    /// The page is scrolled down: the app bar gets its blur and hairline (at the top it is just the title on the sky).
    @State private var scrolled = false
    /// The support report is being collected (logd answers in a few seconds) and sent.
    @State private var savingReport = false

    var body: some View {
        @Bindable var model = model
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
                // «Анимация» (`SettingsKey.animation`, `ReduceMotion`) is hidden until it works: 0.2.11.
                SettingsDivider()
                SettingsToggle("Открывать при входе в систему", isOn: Binding(
                    get: { launchAtLogin.isOn }, set: { launchAtLogin.set($0) }))
                if launchAtLogin.needsApproval {
                    SettingsRow("Разрешите Soroka в разделе «Объекты входа и расширения»") {
                        Button("Открыть") { launchAtLogin.openLoginItemsSettings() }.glassButtonStyle(prominent: false)
                    }
                }
                SettingsDivider()
                SettingsToggle("Скрывать значок в строке меню", caption: "Чтобы открыть настройки, запустите Soroka ещё раз.",
                               isOn: $hideMenuBarIcon)
            }
            SettingsGroup("Текст") {
                // As in the keyboard settings (macOS dictation's «Автопунктуация», iOS's «Автопрописные»).
                SettingsToggle("Автопунктуация", isOn: $punctuation)
                SettingsDivider()
                SettingsToggle("Автопрописные", isOn: $capitalization)
                SettingsDivider()
                SettingsToggle("Голосовые команды: «новая строка», «новый пункт»", isOn: $voiceCommands)
            }
            SettingsGroup("Звук") {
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
                SettingsDivider()
                SettingsToggle("Приглушать звук во время диктовки", isOn: $duckOutput)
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
                SettingsDivider()
                SettingsRow("Лицензии") {
                    Button("Открыть…") {
                        if let file = Bundle.main.url(forResource: "Licenses", withExtension: "txt") { NSWorkspace.shared.open(file) }
                    }
                    .glassButtonStyle(prominent: false)
                }
                SettingsDivider()
                SettingsRow("Отчёт для поддержки") {
                    if savingReport { ProgressView() }
                    Button("Отправить…") {
                        guard let note = SupportReportSharing.confirmSending() else { return }
                        savingReport = true
                        Task {
                            await SupportReportSharing.send(note: note, model: model)
                            savingReport = false
                        }
                    }
                    .glassButtonStyle(prominent: false)
                    .disabled(savingReport)
                }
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
            // `-debugOpenVocabulary 1` (with `-debugOpenSettings 1`): the vocabulary window.
            if UserDefaults.standard.bool(forKey: SettingsKey.debugOpenVocabulary) { open("vocabulary") }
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
        if !model.accessibilityGranted {
            let title: LocalizedStringKey = AccessibilityGrant.isProtectionOverride
                ? "Нужен доступ «Обход защиты системы и приложений»" : "Нужен Универсальный доступ"
            return (title, { model.requestAccessibility() })
        }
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
    /// Taller than the onboarding's 600: nearly the whole page fits (more would not fit a 13-inch screen).
    static let windowHeight: CGFloat = 887
}

private struct SettingsRow<Trailing: View>: View {
    let title: LocalizedStringKey
    let caption: LocalizedStringKey?
    @ViewBuilder var trailing: Trailing

    init(_ title: LocalizedStringKey, caption: LocalizedStringKey? = nil, @ViewBuilder trailing: () -> Trailing) {
        self.title = title
        self.caption = caption
        self.trailing = trailing()
    }

    var body: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(OnboardingFont.text)
                if let caption { Text(caption).font(OnboardingFont.detail).onboardingSecondary() }
            }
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
    let caption: LocalizedStringKey?
    @Binding var isOn: Bool

    init(_ title: LocalizedStringKey, caption: LocalizedStringKey? = nil, isOn: Binding<Bool>) {
        self.title = title
        self.caption = caption
        _isOn = isOn
    }

    var body: some View {
        SettingsRow(title, caption: caption) {
            Toggle(title, isOn: $isOn).labelsHidden().toggleStyle(.switch).tint(.green)
        }
    }
}

private struct SettingsDivider: View {
    var body: some View { Divider().padding(.leading, SettingsRowMetrics.cells.inset) }
}

/// The languages as onboarding cells: ticking one downloads it right away; unticking never deletes (that is the
/// row's trash button).
private struct SettingsLanguages: View {
    @Environment(AppModel.self) private var model
    var delivery = ModelDelivery.shared
    @State private var adding = false

    /// Ticked and suggested languages, and one with a downloaded model that nothing ticked uses (its row deletes it).
    private var rows: [ModelDelivery.LanguageChoice] {
        let choices = delivery.languageChoices
        let used = Set(choices.filter { delivery.selection.contains($0.id) }.map(\.pack.id))
        let suggested = Set(LanguageNames.suggestions.suggested.map(\.rawValue))
        return LanguageNames.ordered(choices.filter {
            delivery.selection.contains($0.id) || suggested.contains(ModelDelivery.language(of: $0.id))
                || !used.contains($0.pack.id) && delivery.isInstalled($0.pack.id) && !delivery.isDevelopmentInstall($0.pack.id)
        })
    }

    var body: some View {
        // The list lives in files and defaults: `installed` and `selection` are read so that it follows them.
        let languages = (delivery.installed, delivery.selection).1.isEmpty ? [] : Routing.dictationLanguages
        if languages.count > 1 {
            @Bindable var model = model
            SettingsRow("Язык диктовки") {
                Picker("Язык диктовки", selection: $model.dictationLanguageChoice) {
                    Text("Автоматически").tag(Language?.none)
                    Divider()
                    ForEach(languages, id: \.self) { Text(verbatim: LanguageNames.endonym($0.rawValue)).tag(Optional($0)) }
                }
                .labelsHidden()
                .fixedSize()
            }
            SettingsDivider()
        }
        ForEach(rows) { choice in
            SettingsLanguageRow(choice: choice, delivery: delivery)
            SettingsDivider()
        }
        SettingsRow("Другие языки") {
            Button("Добавить язык…") { adding = true }
                .glassButtonStyle(prominent: false)
                .sheet(isPresented: $adding) {
                    VStack(spacing: 0) {
                        LanguageList(delivery: delivery, height: 420) {
                            LanguageTilesSection.startIfNeeded(delivery)
                            model.dictationLanguagesChanged()
                        }
                        Divider()
                        HStack {
                            Spacer()
                            Button("Готово") { adding = false }.keyboardShortcut(.defaultAction)
                        }
                        .padding(12)
                    }
                    .frame(width: 400)
                }
        }
        .task { await delivery.refresh() }
    }
}

/// A language cell. Hovering a downloaded model shows a trash button (also in the context menu and as a VoiceOver
/// action); deleting asks first and names every language of the pack. The last model has none: dictation needs it.
private struct SettingsLanguageRow: View {
    let choice: ModelDelivery.LanguageChoice
    let delivery: ModelDelivery
    @Environment(AppModel.self) private var model
    @State private var hovering = false
    @State private var confirming = false
    @State private var failure: String?

    var body: some View {
        let pack = choice.pack
        let removable = delivery.canRemove(pack.id)
        ChoiceCell(leading: LanguageNames.flag(choice.id), title: LanguageNames.endonym(choice.id),
                   secondary: LanguageNames.translated(choice.id),
                   subtitle: LanguageTilesSection.quality(choice, delivery),
                   selected: delivery.selection.contains(choice.id)) {
            delivery.toggle(choice)
            LanguageTilesSection.startIfNeeded(delivery)
            model.dictationLanguagesChanged()
        }
        .disabled(delivery.isRunning)
        .overlay(alignment: .trailing) {
            // Over the cell, not inside it: a button in a button's label gets no clicks of its own.
            if hovering, removable || delivery.isDevelopmentInstall(pack.id) {
                Button { confirming = true } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 13))
                        .frame(width: 28, height: 28)
                        .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .onboardingSecondary()
                .disabled(!removable) // development links (Soroka Dev) are never deleted
                .opacity(removable ? 1 : 0.4)
                .help(removable ? Text("Удалить модель «\(pack.localizedTitle())»") : Text(verbatim: "Модель разработчика: удалить нельзя"))
                .accessibilityHidden(true) // the cell has the action
                .padding(.trailing, SettingsRowMetrics.cells.inset + 20) // left of the checkmark
            }
        }
        .onHover { hovering = $0 }
        .contextMenu {
            if removable { Button("Удалить…", role: .destructive) { confirming = true } }
        }
        .accessibilityActions {
            if removable { Button("Удалить…") { confirming = true } }
        }
        .confirmationDialog("Удалить модель «\(pack.localizedTitle())»?", isPresented: $confirming) {
            Button("Удалить", role: .destructive) { remove() }
        } message: {
            Text("Освободится \(delivery.diskSize(pack.id).fileSize). Модель можно будет скачать снова.")
        }
        .alert("Не удалось удалить модель", isPresented: Binding(get: { failure != nil }, set: { if !$0 { failure = nil } })) {
        } message: {
            Text(failure ?? "")
        }
    }

    private func remove() {
        Task {
            do {
                try await delivery.remove(choice.pack)
                if let chosen = model.dictationLanguageChoice, !DictationLanguage.ticked.contains(chosen) {
                    model.dictationLanguageChoice = nil
                }
            } catch {
                failure = error.localizedDescription
            }
        }
    }
}

// MARK: - Словарь

/// Settings → «Словарь…»: its own window in Settings' look (the night sky, the title in an app bar the page scrolls
/// under).
struct VocabularyView: View {
    /// Scrolled down: the app bar gets its blur and hairline.
    @State private var scrolled = false

    var body: some View {
        VocabularyPage()
            .tint(.white) // no blue on the sky
            .environment(\.choiceCellMetrics, SettingsRowMetrics.cells)
            .padding(.horizontal, 28)
            .padding(.top, 14)
            .padding(.bottom, 24)
            .frame(maxWidth: .infinity)
            .wrappedInScroll()
            .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y + $0.contentInsets.top > 1 } action: { _, now in
                scrolled = now
            }
            .safeAreaInset(edge: .top, spacing: 0) {
                Text("Словарь")
                    .font(OnboardingFont.heading)
                    .frame(maxWidth: .infinity)
                    .frame(height: 52)
                    .background(.ultraThinMaterial.opacity(scrolled ? 1 : 0))
                    .overlay(alignment: .bottom) { Divider().opacity(scrolled ? 0.6 : 0) }
            }
            .environment(\.colorScheme, .dark)
            .background { OnboardingBackground() }
            .ignoresSafeArea(.container, edges: .top)
            .toolbar(removing: .title)
            .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
    }
}

/// The vocabulary's sections: terms to boost in recognition, replacements for recognized text, snippets, the
/// built-in list and the learned pairs (the window above; also the developer settings' tab).
struct VocabularyPage: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var vocabulary = model.vocabulary
        VStack(alignment: .leading, spacing: 22) {
            VocabularyBlock("Имена и термины", note: "По одному на строку, как они пишутся по-русски. Распознавание будет выбирать их чаще.") {
                VocabularyEditor(text: $vocabulary.terms, placeholder: "Мкртчян\nГитлаб\nСбербанк", placeholderLines: 3)
                    .padding(.horizontal, SettingsRowMetrics.cells.inset - 5) // the editor's own text inset
                    .padding(.vertical, 10)
            }
            VocabularyBlock("Замены", note: "По одной на строку в виде «как распознаётся → как вставить».") {
                VocabularyEditor(text: $vocabulary.replacementsText, placeholder: "ютуб → YouTube\nджира → Jira", placeholderLines: 2)
                    .padding(.horizontal, SettingsRowMetrics.cells.inset - 5)
                    .padding(.vertical, 10)
            }
            SnippetsSection(vocabulary: vocabulary)
            BuiltinVocabularySection(vocabulary: vocabulary)
            VocabularyBlock("Автоматически") {
                SettingsToggle("Имена и термины из поля, в которое диктуете", isOn: $vocabulary.useFieldText)
                SettingsDivider()
                SettingsToggle("Учиться на ваших исправлениях", isOn: $vocabulary.learnsFromCorrections)
            } notes: {
                Text("Активно фраз: \(vocabulary.activeCount) (обновляется при нажатии клавиши диктовки).")
                if !vocabulary.rejected.isEmpty {
                    Text("Модель не может записать: \(vocabulary.rejected.prefix(10).joined(separator: ", ")). Для слов на латинице добавьте замену.")
                }
                if !DictationEngineChoice.usesRNNT {
                    Text("Имена и термины учитывает только модель GigaAM v3 RNN-T. Замены работают всегда.")
                }
            }
            if vocabulary.learnsFromCorrections || !vocabulary.learned.learned.isEmpty {
                LearnedVocabularySection(vocabulary: vocabulary)
            }
            #if DEBUG
            Form { CorrectionDiagnosticsSection(diagnostics: model.correctionDiagnostics, vocabulary: vocabulary) }
                .formStyle(.grouped)
                .scrollContentBackground(.hidden)
                .scrollDisabled(true)
                .frame(minHeight: 160)
            #endif
        }
    }
}

/// A titled group of cells with small notes under it (the vocabulary window's sections).
private struct VocabularyBlock<Content: View, Notes: View>: View {
    let title: LocalizedStringKey?
    @ViewBuilder var content: Content
    @ViewBuilder var notes: Notes

    init(_ title: LocalizedStringKey?, @ViewBuilder content: () -> Content, @ViewBuilder notes: () -> Notes) {
        self.title = title
        self.content = content()
        self.notes = notes()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            SettingsGroup(title) { content }
            VStack(alignment: .leading, spacing: 4) { notes }
                .font(OnboardingFont.detail)
                .onboardingSecondary()
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, SettingsRowMetrics.cells.inset)
        }
    }
}

extension VocabularyBlock where Notes == Text {
    init(_ title: LocalizedStringKey, note: LocalizedStringKey, @ViewBuilder content: () -> Content) {
        self.init(title, content: content) { Text(note) }
    }
}

extension VocabularyBlock where Notes == EmptyView {
    init(_ title: LocalizedStringKey, @ViewBuilder content: () -> Content) {
        self.init(title, content: content) { EmptyView() }
    }
}

/// A text area that is as tall as its lines (empty: as tall as the placeholder, shown dimmed inside; at most 14 lines,
/// then it scrolls), with no box of its own: the group or the snippet card is its background.
private struct VocabularyEditor: View {
    @Binding var text: String
    let placeholder: LocalizedStringKey
    /// The placeholder's lines (its height while the text is empty).
    var placeholderLines = 1

    /// `OnboardingFont.text`'s line.
    private static let lineHeight: CGFloat = {
        let font = NSFont.systemFont(ofSize: 13, weight: .medium)
        return ceil(font.ascender - font.descender + font.leading)
    }()

    var body: some View {
        TextEditor(text: $text)
            .font(OnboardingFont.text)
            .scrollContentBackground(.hidden)
            .frame(height: CGFloat(min(lines, 14)) * Self.lineHeight + 4)
            .overlay(alignment: .topLeading) {
                if text.isEmpty {
                    Text(placeholder)
                        .font(OnboardingFont.text)
                        .onboardingSecondary()
                        .padding(.leading, 5) // the editor's own text inset
                        .allowsHitTesting(false)
                }
            }
    }

    private var lines: Int {
        text.isEmpty ? placeholderLines : text.split(separator: "\n", omittingEmptySubsequences: false).count
    }
}

/// Settings → Словарь → «Сниппеты»: a card per snippet, the phrase on top and the text it becomes below (several
/// lines allowed).
private struct SnippetsSection: View {
    @Bindable var vocabulary: Vocabulary

    var body: some View {
        VocabularyBlock("Сниппеты",
                        note: "Скажите фразу, и вместо неё вставится текст как есть. Лучше фраза из двух слов: «мой имейл», «моя подпись».") {
            if vocabulary.snippets.isEmpty {
                SettingsRow("Пока нет сниппетов") { EmptyView() }.onboardingSecondary()
                SettingsDivider()
            }
            ForEach(Array(vocabulary.snippets.indices), id: \.self) { index in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        TextField("Фраза", text: binding(index, \.phrase), prompt: Text("Фраза, например «мой имейл»"))
                            .textFieldStyle(.plain)
                            .font(OnboardingFont.text.weight(.semibold))
                            .labelsHidden()
                        Button("Удалить", systemImage: "xmark.circle.fill") { vocabulary.snippets.remove(at: index) }
                            .labelStyle(.iconOnly)
                            .buttonStyle(.borderless)
                            .foregroundStyle(.tertiary)
                            .help("Удалить")
                    }
                    .padding(.horizontal, SettingsRowMetrics.cells.inset)
                    VocabularyEditor(text: binding(index, \.text), placeholder: "Текст, который вставится")
                        .padding(.horizontal, 5)
                        .padding(.vertical, 6)
                        .background(Color.primary.opacity(0.06), in: .rect(cornerRadius: 8))
                        .padding(.horizontal, SettingsRowMetrics.cells.inset - 4)
                }
                .padding(.vertical, 12)
                SettingsDivider()
            }
            Button("Добавить сниппет", systemImage: "plus") { vocabulary.snippets.append(.init(phrase: "", text: "")) }
                .buttonStyle(.borderless)
                .font(OnboardingFont.text)
                .frame(maxWidth: .infinity, minHeight: SettingsRowMetrics.cells.height, alignment: .leading)
                .padding(.horizontal, SettingsRowMetrics.cells.inset)
        }
    }

    /// Safe while a row is being removed (SwiftUI may still read the old index).
    private func binding(_ index: Int, _ field: WritableKeyPath<SnippetExpander.Snippet, String>) -> Binding<String> {
        Binding(get: { vocabulary.snippets.indices.contains(index) ? vocabulary.snippets[index][keyPath: field] : "" },
                set: { if vocabulary.snippets.indices.contains(index) { vocabulary.snippets[index][keyPath: field] = $0 } })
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

/// The built-in design/development vocabulary (`BuiltinVocabulary`): one switch, and the read-only lists with a
/// checkbox per entry. Nothing here goes into the user's own lists.
private struct BuiltinVocabularySection: View {
    @Bindable var vocabulary: Vocabulary

    var body: some View {
        VocabularyBlock(nil) {
            SettingsToggle("Словарь для дизайна и разработки", isOn: $vocabulary.usesBuiltin)
            if vocabulary.usesBuiltin {
                SettingsDivider()
                list(Text("Замены: \(BuiltinVocabulary.entries.count)"), BuiltinVocabulary.entries.map {
                    ($0.id, "\($0.spoken.joined(separator: ", ")) → \($0.written)")
                })
                SettingsDivider()
                list(Text("Термины: \(BuiltinVocabulary.terms.count)"), BuiltinVocabulary.terms.map { ($0, $0) })
            }
        } notes: {
            Text("""
                Названия сервисов и сокращения вставляются латиницей: «в фигме» → «в Figma», «эй пи ай» → «API». \
                Профессиональные слова вроде «деплой» и «вайрфрейм» распознаются точнее.
                """)
            Text("Снимите флажок, чтобы слово не менялось и не подсказывалось. Ваши замены и термины важнее встроенных.")
        }
    }

    private func list(_ title: Text, _ rows: [(id: String, text: String)]) -> some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(rows, id: \.id) { row in
                    Toggle(isOn: Binding(get: { vocabulary.isBuiltinEnabled(row.id) },
                                         set: { vocabulary.setBuiltin(row.id, enabled: $0) })) {
                        Text(verbatim: row.text)
                    }
                    .toggleStyle(.checkbox)
                }
            }
            .padding(.top, 6)
        } label: {
            title
        }
        .font(OnboardingFont.text)
        .padding(.horizontal, SettingsRowMetrics.cells.inset)
        .padding(.vertical, 11)
    }
}

/// Pairs added from the user's corrections (`Vocabulary.learn`), each with a remove button that also blocks it.
private struct LearnedVocabularySection: View {
    let vocabulary: Vocabulary

    var body: some View {
        VocabularyBlock("Добавлено автоматически") {
            if vocabulary.learned.learned.isEmpty {
                SettingsRow("Пока ничего не добавлено.") { EmptyView() }.onboardingSecondary()
            }
            ForEach(Array(vocabulary.learned.learned.reversed().enumerated()), id: \.element.pair.id) { index, entry in
                if index > 0 { SettingsDivider() }
                HStack {
                    if let replacement = entry.pair.replacement {
                        Text(verbatim: "\(replacement.from) → \(replacement.to)")
                    } else {
                        Text(verbatim: entry.pair.to)
                    }
                    Spacer()
                    Button("Удалить", systemImage: "xmark.circle.fill") { vocabulary.removeLearned(entry.pair) }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.borderless)
                        .foregroundStyle(.tertiary)
                        .help("Удалить и больше не добавлять")
                }
                .font(OnboardingFont.text)
                .padding(.horizontal, SettingsRowMetrics.cells.inset)
                .frame(minHeight: SettingsRowMetrics.cells.height)
            }
        } notes: {
            Text("Если вы дважды исправите одно и то же слово после диктовки, оно появится здесь.")
            Text("Удалённые пары не добавляются снова. Хранятся только сами слова и только на этом Mac.")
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
