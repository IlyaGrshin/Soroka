#if DEBUG
import AppKit
import SorokaCalls
import SorokaInput
import SwiftUI

// Soroka Dev only (not localized): the full settings that the simple Settings page leaves out. Every call setting
// lives here for now; the models and diagnostics pages are in DeveloperModelSettings.swift.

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

    /// Tabs as a segmented control across the top, as the old Settings toolbar.
    var body: some View {
        Group {
            switch page {
            case .dictation: DictationSettings()
            case .vocabulary: ScrollView { VocabularyPage().padding(20) }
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
                Picker("Раздел" as String, selection: $page) {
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
    @Environment(\.openWindow) private var openWindow
    @AppStorage(SettingsKey.dictationEngine) private var engine = SettingsKey.Default.dictationEngine
    @AppStorage(SettingsKey.turnDetection) private var turnDetection = SettingsKey.Default.turnDetection
    @AppStorage(SettingsKey.liveInsertion) private var liveInsertion = SettingsKey.Default.liveInsertion
    @AppStorage(SettingsKey.turnThreshold) private var turnThreshold = SettingsKey.Default.turnThreshold
    @AppStorage(SettingsKey.micKeepWarm) private var micKeepWarm = SettingsKey.Default.micKeepWarm
    private let smartTurnInstalled = ModelLocator.smartTurn() != nil

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                Picker("Модель" as String, selection: $engine) {
                    ForEach(DictationEngineChoice.allCases) { choice in
                        Text(verbatim: choice.isInstalled ? choice.title : "\(choice.title) (не установлена)")
                            .tag(choice.rawValue)
                            .disabled(!choice.isInstalled)
                    }
                }
                LabeledContent("Состояние" as String) {
                    DictationStatus(phase: model.phase)
                }
            } header: {
                Text(verbatim: "Распознавание")
            } footer: {
                Text(verbatim: "\((DictationEngineChoice(rawValue: engine) ?? .auto).detail). После смены модели распознавание перезапускается за несколько секунд.")
            }
            .onChange(of: engine) { Task { await model.restartEngine() } }

            Section {
                Toggle("Убирать «эээ» и слова-паразиты" as String, isOn: $model.removeFillers)
                Toggle("Вставлять текст во время речи" as String, isOn: $liveInsertion)
                LabeledContent("Вид у каретки" as String) {
                    Button("Демо диктовки…" as String) { openWindow(id: "overlay-demo") }
                }
            } header: {
                Text(verbatim: "Текст")
            } footer: {
                Text(verbatim: "Устоявшиеся слова попадают в поле примерно через 0,5\u{00A0}с, не дожидаясь паузы. Итоговый текст не меняется. В приложениях без поддержки Универсального доступа (например, на Electron) текст вставляется реже и крупными кусками.")
            }

            Section {
                Picker("Между диктовками" as String, selection: $micKeepWarm) {
                    ForEach(MicKeepWarm.allCases) { Text(verbatim: $0.title).tag($0.rawValue) }
                }
                .onChange(of: micKeepWarm) { model.applyMicKeepWarm() }
            } header: {
                Text(verbatim: "Микрофон")
            } footer: {
                Text(verbatim: "По умолчанию микрофон выключается сразу после диктовки. Если оставить его включённым, запись начинается мгновенно и не теряет слово, сказанное чуть раньше нажатия клавиши. Всё это время macOS показывает индикатор записи.")
            }

            Section {
                Toggle("Определять конец фразы по смыслу (Smart Turn)" as String, isOn: $turnDetection)
                    .disabled(!smartTurnInstalled)
                    .onChange(of: turnDetection) { Task { await model.restartEngine() } }
                if turnDetection {
                    LabeledContent("Порог" as String) {
                        HStack {
                            Slider(value: $turnThreshold, in: 0.4...0.95, step: 0.05) {
                                Text(verbatim: "Порог")
                            } minimumValueLabel: {
                                Text(verbatim: "Раньше")
                            } maximumValueLabel: {
                                Text(verbatim: "Позже")
                            }
                            .labelsHidden()
                            Text(turnThreshold, format: .number.precision(.fractionLength(2)))
                                .numericValue(Int((turnThreshold * 100).rounded())).frame(width: 36, alignment: .trailing)
                        }
                    }
                }
            } header: {
                Text(verbatim: "Конец фразы")
            } footer: {
                Text(verbatim: smartTurnInstalled
                     ? "Фраза вставляется сразу, как только по интонации понятно, что она закончена, а не после паузы. Чем выше порог, тем реже фраза обрывается раньше времени."
                     : "Модель Smart Turn не установлена. Скачайте модели в разделе «Модели».")
            }

            DictationKeySections()

            Section {
                LabeledContent {
                    SetupStatusLabel(state: model.micGranted ? .done : .missing,
                                     text: model.micGranted ? "Разрешено" : "Не разрешено")
                } label: {
                    Text(verbatim: "Микрофон")
                    Text(verbatim: PermissionCopy.microphone)
                }
                if !model.micGranted {
                    Button("Открыть Системные настройки" as String) { Task { await model.requestMicrophone() } }
                }
                LabeledContent {
                    SetupStatusLabel(state: model.accessibilityGranted ? .done : .missing,
                                     text: model.accessibilityGranted ? "Разрешено" : "Не разрешено")
                } label: {
                    Text(verbatim: "Универсальный доступ")
                    Text(verbatim: PermissionCopy.accessibility(model.dictationKey))
                }
                if !model.accessibilityGranted {
                    Button("Открыть Системные настройки" as String) { model.requestAccessibility() }
                }
            } header: {
                Text(verbatim: "Разрешения")
            }
        }
        .formStyle(.grouped)
        // Grants made in System Settings show up while this tab is open.
        .task { await model.pollSetup() }
    }
}

/// The dictation key picker and, for Fn, its Input Monitoring permission and the 🌐 key setting.
struct DictationKeySections: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Section {
            Picker("Клавиша диктовки" as String, selection: $model.dictationKey) {
                ForEach(DictationKey.allCases) { Text(verbatim: $0.caption).tag($0) }
            }
            let key = model.dictationKey.name.prefix(1).uppercased() + model.dictationKey.name.dropFirst()
            LabeledContent("Удерживайте \(model.dictationKey.name)" as String, value: "диктовка")
            LabeledContent("\(key) + другая клавиша" as String, value: "отмена")
        } header: {
            Text(verbatim: "Клавиша")
        } footer: {
            Text(model.dictationKey.detail)
        }
        if model.dictationKey.needsInputMonitoring {
            Section {
                LabeledContent("Мониторинг ввода" as String) {
                    SetupStatusLabel(state: model.inputMonitoringGranted ? .done : .missing,
                                     text: model.inputMonitoringGranted ? "Разрешено" : "Не разрешено")
                }
                if !model.inputMonitoringGranted {
                    Button("Разрешить…" as String) { model.requestInputMonitoring() }
                    Button("Открыть Системные настройки" as String) { SystemSettingsPane.inputMonitoring.open() }
                }
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: PermissionCopy.inputMonitoring)
                    if !model.inputMonitoringGranted {
                        HStack {
                            Text(verbatim: "Если вы включили Soroka в списке, а статус не изменился, перезапустите Soroka.")
                            Spacer()
                            Button("Перезапустить" as String) { model.relaunch() }.controlSize(.small)
                        }
                    }
                }
            }
            Section {
                LabeledContent("Нажатие клавиши 🌐" as String) {
                    SetupStatusLabel(state: model.fnKeyDoesNothing ? .done : .missing,
                                     text: model.fnKeyDoesNothing ? "Действие не требуется" : "Нужно «действие не требуется»")
                }
                if !model.fnKeyDoesNothing {
                    Button("Открыть настройки клавиатуры" as String) { SystemSettingsPane.keyboard.open() }
                    // macOS 27 drops the preference key for "Do Nothing", so it can't always be read back.
                    if Permissions.fnKeyUsage == nil {
                        Button("«Действие не требуется» уже выбрано" as String) { model.confirmFnKeyDoesNothing() }
                    }
                }
            } footer: {
                Text(verbatim: "Иначе при удержании Fn macOS откроет эмодзи, сменит язык или включит свою диктовку. Откройте Клавиатура и в пункте «Нажатие клавиши 🌐» (или «Нажатие клавиши Fn») выберите «действие не требуется».")
            }
        }
    }
}

extension DictationEngineChoice {
    var title: String {
        switch self {
        case .auto: "Авто"
        case .gigaAMRNNT: "GigaAM v3 RNN-T"
        }
    }

    var detail: String {
        switch self {
        case .auto: "По таблице маршрутизации: лучшая установленная модель с учётом питания, нагрева и памяти"
        case .gigaAMRNNT: "Русская модель без маршрутизации, поддерживает словарь"
        }
    }
}

extension MicKeepWarm {
    var title: String {
        switch self {
        case .off: "Выключать сразу"
        case .minute: "Держать включённым 1 минуту"
        case .always: "Всегда включён"
        }
    }
}

/// One sentence per permission: what Soroka uses it for and what it never does (the system audio one is shared with
/// the Release prompt in `SystemAudioAccess`).
extension PermissionCopy {
    static let microphone = "Soroka включает микрофон, только пока вы держите клавишу диктовки или записываете звонок, и не сохраняет звук."
    static let inputMonitoring = "Soroka реагирует только на клавишу Fn и не видит, что вы печатаете."

    static func accessibility(_ key: DictationKey) -> String {
        let insert = "Soroka вставляет текст туда, где стоит курсор, и читает только поле, в которое вы диктуете."
        return key.needsInputMonitoring ? insert
            : insert + " Через этот же доступ Soroka замечает нажатие клавиши \(key.name) и не видит, что вы печатаете."
    }
}

// MARK: - Звонки

struct CallSettings: View {
    @Environment(CallController.self) private var calls
    @AppStorage(SettingsKey.captionsLanguage) private var captionsLanguage = SettingsKey.Default.captionsLanguage
    @AppStorage(SettingsKey.captionsClickThrough) private var captionsClickThrough = SettingsKey.Default.captionsClickThrough
    @AppStorage(SettingsKey.captionsTextSize) private var captionsTextSize = SettingsKey.Default.captionsTextSize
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
                Toggle("Записывать звонки автоматически" as String, isOn: $calls.autoStart)
            } footer: {
                Text(verbatim: "Запись начинается, когда приложение звонка (Zoom, Телемост, Meet в браузере и другие) включает микрофон, и заканчивается через 15\u{00A0}секунд после звонка. Сохраняется только текст.")
            }
            Section {
                Toggle("Показывать субтитры" as String, isOn: $calls.captionsEnabled)
                Picker("Язык субтитров" as String, selection: $captionsLanguage) {
                    Text(verbatim: "Авто").tag("auto")
                    Text(verbatim: "Русский").tag("ru")
                    Text(verbatim: "Английский").tag("en")
                }
                .pickerStyle(.segmented)
                .disabled(!calls.captionsEnabled)
                Picker("Размер текста" as String, selection: $captionsTextSize) {
                    ForEach(CaptionsTextSize.allCases) { Text(verbatim: $0.title).tag($0.rawValue) }
                }
                .disabled(!calls.captionsEnabled)
                Toggle("Пропускать клики сквозь субтитры" as String, isOn: $captionsClickThrough)
                    .disabled(!calls.captionsEnabled)
            } header: {
                Text(verbatim: "Субтитры")
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    if needsEnglishPack {
                        Text(verbatim: "Для английских субтитров скачайте английский язык в разделе «Модели».")
                    }
                    Text(verbatim: "«Авто» определяет язык по первым секундам речи и заново для каждого нового собеседника. Язык применяется со следующего звонка. Чтобы передвинуть или растянуть панель субтитров, выключите «Пропускать клики сквозь субтитры». Положение и размер панели сохранятся.")
                }
            }
            SystemAudioSection()
        }
        .formStyle(.grouped)
    }
}

extension CaptionsTextSize {
    var title: String {
        switch self {
        case .small: "Мелкий"
        case .medium: "Средний"
        case .large: "Крупный"
        }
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
                Text(verbatim: "Запись системного звука")
                Text(PermissionCopy.systemAudio)
            }
            if !requested {
                Button("Запросить доступ" as String) { Task { await SystemAudioAccess.request() } }
            }
            Button("Открыть Системные настройки" as String) { SystemSettingsPane.systemAudio.open() }
        } header: {
            Text(verbatim: "Разрешения")
        } footer: {
            switch status {
            case .silent:
                Text(verbatim: "Последняя запись прошла без звука приложения. Откройте Системные настройки → Конфиденциальность и безопасность → Запись экрана и системного звука и включите Soroka в списке «Только запись системного звука».")
            case .granted:
                Text(verbatim: "Последняя запись получила звук приложения.")
            case .requested, .notRequested:
                Text(verbatim: "macOS не сообщает приложениям, выдан ли этот доступ. Soroka узнаёт это по первой записи: если звука нет, здесь появится подсказка.")
            }
        }
    }
}

extension Permissions {
    /// System audio recording has no status API: what Soroka knows from its own requests and captures.
    /// `.silent`: the last capture got only silence (`SettingsKey.systemAudioSilent`); `.granted`: a capture got
    /// sound (`systemAudioConfirmed`); `.requested`: asked, answer unknown.
    enum SystemAudio {
        case notRequested, requested, granted, silent

        var state: SetupState {
            switch self {
            case .granted: .done
            case .silent: .missing
            case .requested: .unknown
            case .notRequested: .optional
            }
        }

        var text: String {
            switch self {
            case .granted: "Разрешено"
            case .silent: "Звук не поступает"
            case .requested: "Запрошено"
            case .notRequested: "Soroka спросит при первой записи"
            }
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
                LabeledContent("Папка" as String) {
                    Text(calls.archive.directory.path(percentEncoded: false))
                        .lineLimit(1).truncationMode(.middle)
                        .textSelection(.enabled)
                        .foregroundStyle(.secondary)
                }
                LabeledContent("Звонков" as String) { Text(verbatim: usage.map { "\($0.count)" } ?? "—").numericValue(usage?.count) }
                LabeledContent("Занимают" as String) { Text(verbatim: usage.map { $0.bytes.fileSize } ?? "—").numericValue(usage?.bytes.fileSize) }
                Button("Показать в Finder" as String, systemImage: "folder") { Finder.reveal(calls.archive.directory) }
            } header: {
                Text(verbatim: "Расшифровки звонков")
            } footer: {
                Text(verbatim: "Хранится только текст расшифровок (сжатый), без звука. Поисковый индекс лежит в той же папке.")
            }
            Section {
                Button("Удалить все звонки…" as String, role: .destructive) { confirmingDelete = true }
                    .disabled(busy || usage?.count == 0)  // swiftlint:disable:this empty_count - tuple (count, bytes), not a collection
            } footer: {
                if busy { Text(verbatim: "Дождитесь окончания записи звонка.") }
                if let deleteError { Text(deleteError).foregroundStyle(.red) }
            }
        }
        .formStyle(.grouped)
        .task(id: calls.transcripts.count) { refresh() }
        .confirmationDialog("Удалить все расшифровки звонков?" as String, isPresented: $confirmingDelete) {
            Button("Удалить \(usage?.count ?? 0) звонков" as String, role: .destructive) { deleteAll() }
        } message: {
            Text(verbatim: "Это действие нельзя отменить.")
        }
    }

    private func refresh() {
        usage = calls.archive.usage()
    }

    private func deleteAll() {
        do {
            try calls.deleteAll()
            deleteError = nil
        } catch {
            deleteError = "Не удалось удалить звонки. \(error.localizedDescription)"
        }
        refresh()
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
                        Text(verbatim: "Версия \(version)").foregroundStyle(.secondary)
                        Text(verbatim: "Диктовка и расшифровка звонков на этом Mac").foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)
            }
            UpdatesSection()
            Section("Конфиденциальность" as String) {
                Label("Soroka никуда не отправляет ни звук, ни текст. В сеть она выходит за моделями и обновлениями, а технические метрики отправляет, только если вы это разрешили." as String, systemImage: "network.slash")
                Label("Все модели распознавания работают на этом Mac: на Neural Engine, CPU и GPU." as String, systemImage: "cpu")
                Label("Звук не сохраняется. От звонков остаётся только текст расшифровки. Удалить его можно в разделе «Хранилище»." as String, systemImage: "waveform.slash")
                Label("Словарь и настройки хранятся только на этом Mac." as String, systemImage: "lock")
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
            Toggle("Проверять обновления автоматически" as String, isOn: $updates.automaticallyChecks)
            Toggle("Бета-версии" as String, isOn: $updates.beta)
            Button("Проверить обновления…" as String) { updates.checkForUpdates() }
                .disabled(!updates.isAvailable)
        } header: {
            Text(verbatim: "Обновления")
        } footer: {
            if let reason = updates.unavailableReason {
                Text(reason)
            } else {
                Text(verbatim: "Раз в день Soroka проверяет, есть ли новая версия, и предлагает установить её. Бета-версии выходят раньше, но могут работать нестабильно.")
            }
        }
    }
}

/// Technical metrics with the last send and a manual send (the simple Settings page has its own switch).
struct TelemetrySection: View {
    @Bindable private var telemetry = Telemetry.shared
    @State private var showsPayload = false

    var body: some View {
        Section {
            Toggle("Отправлять технические метрики" as String, isOn: Binding(
                get: { telemetry.consent == .granted },
                set: { telemetry.choose($0) }))
                .disabled(!telemetry.isAvailable && telemetry.consent != .granted)
            if telemetry.consent == .granted {
                LabeledContent("Последняя отправка" as String) {
                    if let date = telemetry.lastSent {
                        Text(date, format: .dateTime.day().month().hour().minute())
                    } else {
                        Text(verbatim: "Ещё не было")
                    }
                }
            }
            Button("Что отправляется…" as String) { showsPayload = true }
            if telemetry.isAvailable {
                HStack {
                    Button("Отправить сейчас" as String) { Task { await telemetry.sendNow() } }
                    if let status = telemetry.devStatus { Text(verbatim: status).foregroundStyle(.secondary) }
                }
            }
        } header: {
            Text(verbatim: "Технические метрики")
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text(TelemetryCopy.explanation)
                Text(TelemetryCopy.neverSent)
                if let reason = telemetry.unavailableReason { Text(reason) }
            }
        }
        .sheet(isPresented: $showsPayload) { TelemetryPayloadView() }
    }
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

#Preview("О программе") {
    AboutSettings()
        .frame(width: 600, height: 500)
}
#endif
