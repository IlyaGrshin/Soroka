import AppKit
import os
import SorokaDelivery
import SorokaInference
import SorokaMetrics
import SorokaTelemetry

private let supportLog = Logger(subsystem: "com.grshn.soroka", category: "support")

/// Settings → Ещё → «Отчёт для поддержки» → «Отправить…»: a `SupportReport` the user sends to the developer, asked
/// first, then `SupportReportUpload` to soroka-nest, which forwards it to the developer's Telegram and answers with a
/// code. The app's state is read on the main actor; the log (logd takes a few seconds), the models folder and the
/// upload run off it. No identifiers beyond what the log already has: no microphone names, no vocabulary, no text.
@MainActor enum SupportReportSharing {
    private static let contents = String(localized: """
        В отчёте журнал работы Soroka с последнего запуска, замеры скорости, разрешения и модели. \
        Текста диктовок, звонков и звука в нём нет.
        """)

    /// What the user wants to add («Что случилось?», may be empty); nil when they cancel.
    static func confirmSending() -> String? {
        let alert = NSAlert()
        alert.messageText = String(localized: "Отправить отчёт разработчику?")
        alert.informativeText = contents + "\n\n" + String(localized: "Опишите, что случилось, если хотите.")
        let note = NSTextField(frame: NSRect(x: 0, y: 0, width: 300, height: 64))
        note.placeholderString = String(localized: "Что случилось?")
        note.usesSingleLineMode = false
        note.cell?.wraps = true
        note.cell?.isScrollable = false
        alert.accessoryView = note
        alert.addButton(withTitle: String(localized: "Отправить"))
        alert.addButton(withTitle: String(localized: "Отменить"))
        alert.window.initialFirstResponder = note
        guard alert.runModal() == .alertFirstButtonReturn else { return nil }
        return note.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func send(note: String, model: AppModel) async {
        let report = await report(model: model, note: note)
        let upload = SupportReportUpload(baseURL: AppInfo.modelsURL, hmacKey: NestCredentials.hmacKey,
                                         appVersion: AppInfo.shortVersion ?? "0")
        let code: String?
        do {
            code = try await Task.detached(priority: .userInitiated) { try await upload.send(report.text()) }.value
        } catch {
            code = nil
            supportLog.error("support report: not sent, \(String(describing: error), privacy: .public)")
        }
        guard let code else {
            alert(String(localized: "Не удалось отправить отчёт"),
                  String(localized: "Проверьте подключение к интернету и отправьте ещё раз."))
            return
        }
        supportLog.info("support report: sent")
        let alert = NSAlert()
        alert.messageText = String(localized: "Отчёт отправлен")
        alert.informativeText = String(localized: "Код отчёта: \(code). Назовите его, когда будете писать о проблеме.")
        alert.addButton(withTitle: String(localized: "Скопировать код"))
        alert.addButton(withTitle: String(localized: "Готово"))
        if alert.runModal() == .alertFirstButtonReturn {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(code, forType: .string)
        }
    }

    /// The report as of now; `note` (the user's words) goes first.
    private static func report(model: AppModel, note: String = "") async -> SupportReport {
        let now = Date()
        model.refreshPermissions()
        let launchedAt = NSRunningApplication.current.launchDate ?? now
        let title = "\(AppInfo.name) \(AppInfo.version) support report, \(SupportReport.timestamp(now))"
        let channel = Telemetry.shared.channel
        let state = appSection(model, launchedAt: launchedAt, channel: channel)
        let permissions = permissionsSection(model)
        let delivery = deliveryLines() + loadLines(now: now)
        let settings = settingsSection()
        let metrics = PerfSnapshotExport(metrics: PerfRecorder.shared.snapshot(),
                                         environment: .current(launchedAt: launchedAt, now: now),
                                         label: MetricLabels.title).markdown()
        let noteSection: [SupportReport.Section] = note.isEmpty ? [] : [.init("Note", note.components(separatedBy: .newlines))]

        return await Task.detached(priority: .userInitiated) { () -> SupportReport in
            var log: [SupportReport.LogLine] = []
            var logNote: String?
            do {
                let read = try SupportReport.readLog(since: launchedAt)
                log = read.lines
                if read.dropped > 0 { logNote = "\(read.dropped) older lines dropped" }
            } catch {
                logNote = "log unavailable: \(error)"
            }
            let crashes = SupportReport.crashReports(
                of: ProcessInfo.processInfo.processName,
                in: URL.libraryDirectory.appending(path: "Logs/DiagnosticReports"))
            return SupportReport(
                title: title,
                sections: noteSection + [state, macSection(channel: channel), permissions,
                                         .init("Models", modelLines() + delivery), settings,
                                         .init("Crash reports", crashes)],
                metrics: metrics, log: log, logNote: logNote)
        }.value
    }

    private static func alert(_ message: String, _ information: String) {
        let alert = NSAlert()
        alert.messageText = message
        alert.informativeText = information
        alert.runModal()
    }

    private static func appSection(_ model: AppModel, launchedAt: Date, channel: String) -> SupportReport.Section {
        .init("App", [
            "Build: \(AppInfo.name) \(AppInfo.version), \(channel)",
            "Launched: \(SupportReport.timestamp(launchedAt))",
            "Phase: \(String(describing: model.phase))",
            "Dictation model: \(model.modelDescription), installed: \(yesNo(model.hasDictationModel))",
        ])
    }

    private static func permissionsSection(_ model: AppModel) -> SupportReport.Section {
        let defaults = UserDefaults.standard
        return .init("Permissions", [
            "Microphone: \(String(describing: model.micStatus))",
            "Accessibility: \(yesNo(model.accessibilityGranted))",
            "Input Monitoring: \(yesNo(model.inputMonitoringGranted))",
            "Dictation key: \(model.dictationKey.rawValue)",
            "🌐 key does nothing: \(yesNo(model.fnKeyDoesNothing)) (AppleFnUsageType \(Permissions.fnKeyUsage.map(String.init) ?? "absent"))",
            "System audio: requested \(yesNo(defaults.bool(forKey: SettingsKey.systemAudioRequested))), "
                + "confirmed \(yesNo(defaults.bool(forKey: SettingsKey.systemAudioConfirmed))), "
                + "silent \(yesNo(defaults.bool(forKey: SettingsKey.systemAudioSilent)))",
        ])
    }

    private static func deliveryLines() -> [String] {
        let delivery = ModelDelivery.shared
        return [
            "Languages: \(delivery.selection.sorted().joined(separator: ", "))",
            "Manifest: \(String(describing: delivery.manifestState))",
            "Downloads: \(String(describing: delivery.activity))\(delivery.notice.map { ", \($0)" } ?? "")",
            "Free space: \(delivery.freeBytes.map { $0.formatted(.byteCount(style: .file)) } ?? "—")",
        ] + (delivery.unavailableReason.map { ["Unavailable: \($0)"] } ?? [])
    }

    /// Model loads still running (a hung Neural Engine compile is one that has been «started» for minutes).
    private static func loadLines(now: Date) -> [String] {
        let loads = ModelLoadEvents.inProgress
        guard !loads.isEmpty else { return ["Loads in progress: none"] }
        return loads.map { event in
            "Loading: \(event.load.file) on \(event.load.unit), \(event.kind) for \(Int(now.timeIntervalSince(event.date))) s"
        }
    }

    /// Settings that change how dictation and calls run; raw values, as `defaults read` would show them.
    private static func settingsSection() -> SupportReport.Section {
        let defaults = UserDefaults.standard
        let keys = [
            SettingsKey.onboardingCompleted, SettingsKey.dictationEngine, SettingsKey.liveInsertion,
            SettingsKey.punctuation, SettingsKey.capitalization, SettingsKey.voiceCommands, SettingsKey.duckOutput,
            SettingsKey.micKeepWarm, SettingsKey.turnDetection, SettingsKey.streamingPartials,
            SettingsKey.captionsEnabled, SettingsKey.captionsLanguage, SettingsKey.autoStartCallRecording,
            SettingsKey.animation, Telemetry.consentKey,
        ]
        var lines = keys.map { "\($0): \(defaults.object(forKey: $0).map { "\($0)" } ?? "—")" }
        // Whether a microphone was chosen, not its name (it often carries the owner's name).
        lines.append("\(SettingsKey.micChoice): \(defaults.object(forKey: SettingsKey.micChoice) == nil ? "automatic" : "chosen")")
        return .init("Settings", lines)
    }

    private nonisolated static func macSection(channel: String) -> SupportReport.Section {
        let machine = Telemetry.environment(channel: channel).machine
        return .init("Mac", [
            "\(machine.model), \(machine.chip), \(machine.ramGB) GB",
            "macOS \(machine.macOS) (\(machine.macOSBuild)), interface \(machine.uiLanguage)",
        ])
    }

    /// Each installed pack and whether its files are still on disk (a missing file is a common «не работает»).
    private nonisolated static func modelLines() -> [String] {
        let root = ModelLocator.modelsDirectory
        let installed = InstalledPacks.load(from: root).packs.values.sorted { $0.id < $1.id }
        let packs = installed.map { pack in
            let missing = pack.files.filter { ModelLayout.resolve($0, root: root, packIDs: [pack.id]) == nil }
            let files = missing.isEmpty ? "all \(pack.files.count) files present"
                : "missing \(missing.count) of \(pack.files.count): \(missing.joined(separator: ", "))"
            return "\(pack.id) \(pack.version), \(pack.installedBytes.formatted(.byteCount(style: .file))), \(files)"
        }
        return ["Folder: \((root.path as NSString).abbreviatingWithTildeInPath)"] + (packs.isEmpty ? ["No packs installed"] : packs)
    }

    private nonisolated static func yesNo(_ value: Bool) -> String { value ? "yes" : "no" }
}
