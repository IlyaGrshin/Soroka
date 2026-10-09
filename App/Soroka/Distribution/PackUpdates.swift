import AppKit
import Observation
import os
import SorokaDelivery
import SwiftUI

private let updateLog = Logger(subsystem: "com.grshn.soroka", category: "delivery")

/// Background updates of the installed model packs: about two minutes after launch (if the last check is over an
/// hour old), then every day while running and after waking from sleep, it fetches the small signed manifest. A newer
/// version of an installed pack (for this app version and runtime: the Core ML variant unless Core AI is forced) is
/// downloaded in the background between sessions, outside Low Power Mode, on a network that is neither expensive nor
/// constrained and with room on disk (`PackAutoUpdate` decides). A call or Low Power Mode pauses the download (the
/// bytes stay for the next try); the files are swapped only when no dictation, recognizer load, call or captions is
/// running, then `modelPacksChanged` rebuilds the engines (`AppModel`, `CallController`). Nothing is installed or
/// removed in the background, nothing shows outside Settings → Модели, and first-run setup is left alone.
///
/// Exception, the runtime migration (`ModelDelivery.migrateRuntimeIfNeeded`): packs installed for Core AI by an older
/// app on macOS 27 get their Core ML variant right after launch as a visible run (the setup progress in the menu),
/// since the move is a one-time download of every pack; the old files keep dictation working until the swap.
///
/// `defaults write com.grshn.soroka packAutoUpdate -bool NO` turns it off. Debug: `packUpdateInterval` (seconds)
/// shortens every delay; Settings → Модели has «Проверить пакеты сейчас».
@MainActor @Observable
final class PackUpdater {
    static let shared = PackUpdater()

    enum Status: Equatable {
        case idle
        case updating
        case updated(Date)
        case deferred(PackAutoUpdate.Deferral)
    }

    /// For Settings → Модели (a quiet line) and the developer section.
    private(set) var status: Status = .idle
    /// Installed packs whose newer version needs a newer app (pack id → minimum version), from the last look.
    private(set) var blocked: [String: String] = [:]
    private(set) var lastCheck: Date?
    /// What the last look decided (developer section; no text or identifiers).
    private(set) var lastResult = ""

    static let enabledKey = "packAutoUpdate"
    static let lastCheckKey = "packUpdateLastCheck"
    /// An update was found but not installed yet (deferred, paused, failed): the next launch looks again at once.
    static let pendingKey = "packUpdatePending"
    /// Debug: seconds between checks (`PackAutoUpdate.Schedule.testing`).
    static let intervalKey = "packUpdateInterval"

    @ObservationIgnored private weak var model: AppModel?
    @ObservationIgnored private weak var calls: CallController?
    @ObservationIgnored private var loop: Task<Void, Never>?
    @ObservationIgnored private var observers: [any NSObjectProtocol] = []
    /// The last background transfer was refused on an expensive or constrained network.
    @ObservationIgnored private var restrictedAt: Date?
    /// The last background run failed (not paused or refused): no new run before the next daily check.
    @ObservationIgnored private var failedAt: Date?
    /// Why the updater paused the running download.
    @ObservationIgnored private var pauseReason: PackAutoUpdate.Deferral?
    @ObservationIgnored private var looking = false

    private init() {}

    var isEnabled: Bool { UserDefaults.standard.object(forKey: Self.enabledKey) as? Bool ?? true }

    var schedule: PackAutoUpdate.Schedule {
        #if DEBUG
        let seconds = UserDefaults.standard.double(forKey: Self.intervalKey)
        if seconds > 0 { return .testing(interval: seconds) }
        #endif
        return PackAutoUpdate.Schedule()
    }

    /// Starts the schedule (once, at launch). `model` and `calls` tell when a session is running.
    func start(model: AppModel, calls: CallController) {
        guard loop == nil else { return }
        self.model = model
        self.calls = calls
        lastCheck = UserDefaults.standard.object(forKey: Self.lastCheckKey) as? Date
        ModelDelivery.removeCoreAICacheIfPending()
        loop = Task { [weak self] in
            // Packs installed for Core AI by an older app: their Core ML variant first, visibly (a few seconds in, so
            // the launch's own model loads start first).
            try? await Task.sleep(for: .seconds(5))
            await self?.migrateRuntime()
            try? await Task.sleep(for: .seconds(max(0, (self?.schedule.launchDelay ?? 120) - 5)))
            await self?.look(.launch)
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(self?.schedule.tick ?? 1_800))
                await self?.look(.timer)
            }
        }
        // After waking the network needs a moment.
        observers.append(NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { _ in
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(30))
                await Self.shared.migrateRuntime() // a migration that failed offline tries again
                await Self.shared.look(.wake)
            }
        })
        // Low Power Mode on: pause a running download; off: a deferred one may start.
        observers.append(NotificationCenter.default.addObserver(
            forName: Notification.Name.NSProcessInfoPowerStateDidChange, object: nil, queue: .main) { _ in
            Task { @MainActor in Self.shared.powerChanged() }
        })
    }

    /// The runtime migration (`ModelDelivery.migrateRuntimeIfNeeded`), once onboarding is done (its own download
    /// installs the right variant). Does nothing when no pack needs it. A running session is fine: files are swapped
    /// only between sessions (`ModelDelivery.swapGate`).
    private func migrateRuntime() async {
        guard UserDefaults.standard.bool(forKey: SettingsKey.onboardingCompleted) else { return }
        await ModelDelivery.shared.migrateRuntimeIfNeeded()
        if ModelDelivery.shared.isRunning, !ModelDelivery.shared.isBackgroundRun { lastResult = "runtime migration started" }
    }

    /// Debug: check now (the manifest is fetched whatever the schedule says; the download conditions still apply).
    func checkNow() {
        Task { await look(.manual) }
    }

    /// The state that decides (`PackAutoUpdate`).
    func conditions(now: Date = .now) -> PackAutoUpdate.Conditions {
        let delivery = ModelDelivery.shared
        let dictation: Bool = switch model?.phase {
        case .listening?, .processing?, .starting?: true
        default: false
        }
        var call = calls?.startingSince != nil
        switch calls?.phase {
        case .recording?, .captioning?, .processing?: call = true
        default: break
        }
        let restricted = restrictedAt.map { now.timeIntervalSince($0) < schedule.tick * 0.9 } ?? false
        return PackAutoUpdate.Conditions(
            setupComplete: UserDefaults.standard.bool(forKey: SettingsKey.onboardingCompleted) && (model?.hasDictationModel ?? false),
            dictationActive: dictation, callActive: call,
            deliveryBusy: delivery.activity == .running || delivery.activity == .paused,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled, restrictedNetwork: restricted,
            freeBytes: ModelDelivery.freeSpace())
    }

    /// The downloader's swap gate: no session has the installed files open.
    static func canSwapNow() -> Bool {
        PackAutoUpdate.canSwap(shared.conditions())
    }

    // MARK: Checking

    /// Fetches the manifest when due, then decides about the installed packs (also with an earlier manifest: a
    /// deferred download is retried on every tick).
    private func look(_ trigger: PackAutoUpdate.Trigger) async {
        guard isEnabled, !looking, !ModelDelivery.shared.isBackgroundRun else { return }
        looking = true
        defer { looking = false }
        let delivery = ModelDelivery.shared
        let now = Date.now
        // An update left waiting before a relaunch is looked for again at launch, not a day later.
        let pending = trigger == .launch && delivery.manifest == nil && UserDefaults.standard.bool(forKey: Self.pendingKey)
        if pending || schedule.isDue(trigger, lastCheck: lastCheck, now: now) {
            guard PackAutoUpdate.canCheck(conditions(now: now)) else {
                lastResult = "check deferred (setup or a download is running)"
                return
            }
            guard await delivery.checkManifest() != nil else {
                lastResult = "manifest unavailable (\(trigger.rawValue))"
                return
            }
            lastCheck = now
            UserDefaults.standard.set(now, forKey: Self.lastCheckKey)
        }
        guard let manifest = delivery.manifest else { return }
        let plan = PackAutoUpdate.plan(manifest: manifest, installed: delivery.installed,
                                       architecture: delivery.configuration.architecture,
                                       appVersion: delivery.configuration.appVersion, runtime: delivery.configuration.runtime)
        blocked = plan.blocked
        let decision = PackAutoUpdate.decide(plan, conditions: conditions())
        updateLog.info("pack updates (\(trigger.rawValue, privacy: .public)): \(String(describing: decision), privacy: .public)")
        UserDefaults.standard.set(decision != .upToDate, forKey: Self.pendingKey)
        switch decision {
        case .upToDate:
            lastResult = plan.blocked.isEmpty ? "up to date" : "up to date; blocked: \(plan.blocked.keys.sorted())"
            if case .deferred = status { status = .idle }
        case .deferred(let reason):
            lastResult = "deferred: \(reason.rawValue)"
            status = .deferred(reason)
        case .download(let plan):
            // A failed run (host or file error) is not repeated every tick: once a day, or from the Debug button.
            if let failedAt, now.timeIntervalSince(failedAt) < schedule.interval, trigger != .manual {
                lastResult = "failed earlier; next try after the next daily check"
                return
            }
            await download(plan)
        }
    }

    private func download(_ plan: InstallPlan) async {
        status = .updating
        pauseReason = nil
        lastResult = "downloading \(plan.steps.map(\.id))"
        // A call or Low Power Mode pauses the transfer (not the extraction or the wait for the swap).
        let watch = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(5))
                guard let self, !Task.isCancelled else { return }
                let downloading = ModelDelivery.shared.stages.values.contains(.downloading)
                if downloading, let reason = PackAutoUpdate.shouldPause(conditions()) {
                    pauseReason = reason
                    ModelDelivery.shared.pauseForUpdater()
                    return
                }
            }
        }
        let outcome = await ModelDelivery.shared.applyInBackground(plan)
        watch.cancel()
        lastResult = "download: \(outcome)"
        updateLog.info("pack update run: \(String(describing: outcome), privacy: .public)")
        failedAt = outcome == .failed ? .now : nil
        if outcome == .installed { UserDefaults.standard.set(false, forKey: Self.pendingKey) }
        switch outcome {
        case .installed:
            restrictedAt = nil
            status = .updated(.now)
        case .paused:
            status = pauseReason.map(Status.deferred) ?? .idle
        case .restrictedNetwork:
            restrictedAt = .now
            status = .deferred(.restrictedNetwork)
        case .cancelled, .failed, .busy:
            status = .idle
        }
    }

    private func powerChanged() {
        if ProcessInfo.processInfo.isLowPowerModeEnabled {
            if ModelDelivery.shared.isBackgroundRun, ModelDelivery.shared.stages.values.contains(.downloading) {
                pauseReason = .lowPower
                ModelDelivery.shared.pauseForUpdater()
            }
        } else if status == .deferred(.lowPower) {
            Task { await look(.timer) }
        }
    }
}

// MARK: - Settings → Модели

/// One quiet line about background updates (nothing while there is nothing to say).
struct PackUpdateStatusRow: View {
    var updater = PackUpdater.shared
    var delivery = ModelDelivery.shared

    var body: some View {
        if let minimum = updater.blocked.values.max(by: { !AppVersion.isAtLeast($0, $1) }) {
            Label("Новые версии моделей работают с Soroka \(minimum) или новее. Обновите приложение.", systemImage: "info.circle")
                .foregroundStyle(.secondary)
        }
        switch updater.status {
        case .updating where delivery.isBackgroundRun:
            Label("Модели обновляются в фоне…", systemImage: "arrow.down.circle").foregroundStyle(.secondary)
        case .updated(let date):
            Label("Модели обновлены \(date.formatted(date: .abbreviated, time: .shortened))", systemImage: "checkmark.circle")
                .foregroundStyle(.secondary)
        case .deferred(.lowPower):
            Label("Обновление моделей скачается, когда выключится режим энергосбережения.", systemImage: "clock")
                .foregroundStyle(.secondary)
        case .deferred(.restrictedNetwork):
            Label("Эта сеть экономит трафик, поэтому обновление моделей скачается позже.", systemImage: "clock")
                .foregroundStyle(.secondary)
        case .deferred(.lowDisk):
            Label("Для обновления моделей не хватает места. Освободите место на диске.", systemImage: "externaldrive.badge.exclamationmark")
                .foregroundStyle(.secondary)
        default:
            EmptyView()
        }
    }
}

#if DEBUG
/// Settings → Модели (Debug): run the background check now and see what it decided.
struct PackUpdateDevSection: View {
    var updater = PackUpdater.shared

    var body: some View {
        Section {
            HStack {
                Button("Проверить пакеты сейчас" as String, systemImage: "arrow.clockwise") { updater.checkNow() }
                Spacer()
                Text(verbatim: updater.lastCheck.map { "проверено \($0.formatted(date: .omitted, time: .standard))" } ?? "ещё не проверялось")
                    .foregroundStyle(.secondary)
            }
            LabeledContent("Итог" as String) { Text(verbatim: updater.lastResult.isEmpty ? "—" : updater.lastResult) }
            LabeledContent("Интервал" as String) {
                Text(verbatim: "\(Int(updater.schedule.interval))\u{00A0}с, такт \(Int(updater.schedule.tick))\u{00A0}с")
            }
        } header: {
            Text(verbatim: "Автообновление пакетов (только Debug)")
        } footer: {
            Text(verbatim: "Интервал: defaults write com.grshn.soroka.dev packUpdateInterval -int 120 (секунды, затем перезапуск). "
                 + "Выключить: defaults write com.grshn.soroka.dev packAutoUpdate -bool NO. "
                 + "Обновляются только уже установленные пакеты, файлы заменяются только между сессиями.")
        }
    }
}
#endif
