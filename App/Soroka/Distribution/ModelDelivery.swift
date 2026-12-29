import Foundation
import Observation
import os
import Security
import SorokaCore
import SorokaDelivery
import SorokaInference
import SorokaMetrics
import SorokaNest

private let deliveryLog = Logger(subsystem: "com.grshn.soroka", category: "delivery")

extension Notification.Name {
    /// Model packs were installed or removed: engines and routes should be rebuilt. When installed files were replaced
    /// (an update), `userInfo[ModelDelivery.replacedPacksKey]` lists those packs: engines loaded from them must be
    /// rebuilt even if the route is unchanged (same paths, new files).
    static let modelPacksChanged = Notification.Name("SorokaModelPacksChanged")
}

/// Keys for the model host. Release: injected at build time from the keychain into the gitignored
/// `Generated/NestSecrets.swift` (`Tools/gen_nest_secrets.sh`, a pre-build phase). Debug: the same, or read from the
/// keychain at run time when the build phase found nothing. These keys keep casual scrapers off the host; they are
/// not DRM. Integrity comes from the signed manifest (public key in Info.plist).
enum NestCredentials {
    static var hmacKey: Data {
        if !NestSecrets.hmacKey.isEmpty { return NestSecrets.hmacKey }
        #if DEBUG
        return keychainHex("soroka-nest-hmac") ?? Data()
        #else
        return Data()
        #endif
    }

    static var packKey: Data {
        if !NestSecrets.packKey.isEmpty { return NestSecrets.packKey }
        #if DEBUG
        return keychainHex("soroka-pack-key") ?? Data()
        #else
        return Data()
        #endif
    }

    #if DEBUG
    /// Generic password `service` (hex text) from the login keychain.
    private static func keychainHex(_ service: String) -> Data? {
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                    kSecReturnData as String: true, kSecMatchLimit as String: kSecMatchLimitOne]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess, let data = item as? Data else { return nil }
        return Data(hex: String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
    }
    #endif
}

/// Model packs for the UI: the signed manifest, what is installed, the language selection and the running download.
/// The only network requests are the manifest (when the Languages step or Settings → Модели is shown, on "Проверить",
/// and about once a day for background updates, `PackUpdater`), the pack archives the user chose and updates of the
/// installed ones — all to `SorokaModelsURL`, without identifiers.
@MainActor @Observable
final class ModelDelivery {
    static let shared = ModelDelivery()

    enum ManifestState: Equatable {
        case idle, loading, loaded
        case failed(String)
    }

    enum Activity: Equatable {
        case idle, running, paused
        case failed(String)
    }

    enum Stage: Equatable {
        case waiting, downloading, extracting, installed
    }

    /// UserDefaults: selected languages ("ru", "en", "de"…, `compactCode`).
    nonisolated static let languagesKey = "modelLanguages"
    /// `modelPacksChanged` userInfo: `[String]` ids of packs whose installed files were replaced.
    nonisolated static let replacedPacksKey = "replacedPacks"

    /// How a background update run ended (`applyInBackground`).
    enum BackgroundOutcome: Equatable {
        case installed, paused, cancelled, restrictedNetwork, failed
        /// Another run owns the downloader, or the user paused one.
        case busy
    }

    let catalog = ModelLocator.catalog
    let configuration: ModelDownloader.Configuration
    private let downloader: ModelDownloader
    /// Background updates: the same host and files, but URLSession may not use an expensive or constrained network.
    private let backgroundDownloader: ModelDownloader
    /// The downloader of the running or paused run (Pause and Cancel go to it).
    @ObservationIgnored private var activeDownloader: ModelDownloader
    /// The running run is a background update (`PackUpdater`): it adds nothing to the setup progress, shows no error
    /// and announces the replaced packs once at the end.
    private(set) var isBackgroundRun = false
    /// The background run was paused by `PackUpdater` (a call, Low Power Mode), not by the user.
    @ObservationIgnored private var pausedByUpdater = false
    /// Packs of the running run that replace installed files (updates).
    @ObservationIgnored private var replacing: Set<String> = []

    private(set) var manifest: PackManifest?
    private(set) var manifestState: ManifestState = .idle
    private(set) var installed: InstalledPacks
    private(set) var progress: [String: DownloadProgress] = [:]
    private(set) var stages: [String: Stage] = [:]
    private(set) var activity: Activity = .idle
    /// Last retry notice while downloading ("Повтор через 4 с…").
    private(set) var notice: String?
    /// Free space on the models volume (refreshed with the manifest).
    private(set) var freeBytes: Int64?
    /// Packs of the current (or last) run in download order, with their download sizes: the setup progress
    /// (`SetupProgress`) counts bytes and «1 из 3» against them. Cleared by Cancel.
    private(set) var runSteps: [RunStep] = []
    /// Last measured transfer rate of this run (kept between packs, so the next pack's ETA starts from it).
    private(set) var measuredRate: Double?
    /// The last run installed everything it planned (the next `apply` is a new run).
    @ObservationIgnored private var runComplete = false

    struct RunStep: Equatable {
        let id: String
        let bytes: Int64
    }

    var selection: Set<String> {
        didSet { UserDefaults.standard.set(selection.sorted(), forKey: Self.languagesKey) }
    }

    private var run: Task<Void, Never>?
    #if DEBUG
    /// Built by `preview(…)`: state is fixed, nothing is fetched.
    @ObservationIgnored private var isPreview = false
    #endif

    private init() {
        let configuration = ModelDownloader.Configuration(
            baseURL: AppInfo.modelsURL, hmacKey: NestCredentials.hmacKey, packKey: NestCredentials.packKey,
            manifestPublicKey: AppInfo.manifestPublicKey, appVersion: AppInfo.shortVersion ?? "0",
            modelsDirectory: ModelLocator.modelsDirectory)
        self.configuration = configuration
        let foreground = ModelDownloader(configuration: configuration)
        downloader = foreground
        activeDownloader = foreground
        var background = configuration
        background.allowsExpensiveNetwork = false
        background.allowsConstrainedNetwork = false
        backgroundDownloader = ModelDownloader(configuration: background)
        installed = InstalledPacks.load(from: ModelLocator.modelsDirectory)
        if let saved = UserDefaults.standard.stringArray(forKey: Self.languagesKey) {
            selection = Set(saved)
        } else {
            let present = ModelLocator.installedLanguages
            let english = Locale.preferredLanguages.first?.hasPrefix("en") == true
            selection = present.isEmpty ? (english ? ["ru", "en"] : ["ru"]) : present
        }
    }

    /// Why downloads can't work in this build (nil = configured).
    var unavailableReason: String? {
        configuration.missing.isEmpty ? nil : DeliveryError.notConfigured(configuration.missing.joined(separator: ", ")).localizedDescription
    }

    var isRunning: Bool { activity == .running }

    /// The selection code of a language's small model (TinyASR), offered instead of the large one («ru.compact»).
    nonisolated static func compactCode(_ language: String) -> String { language + ".compact" }

    /// The language of a selection code: «en» for both «en» and «en.compact».
    nonisolated static func language(of code: String) -> String { code.split(separator: ".").first.map(String.init) ?? code }

    struct LanguageChoice: Identifiable {
        /// Language code, or `compactCode`.
        let id: String
        let pack: PackSpec
    }

    /// The selectable languages, one per cell, in `Language` order; a language's small model follows its large one.
    var languageChoices: [LanguageChoice] {
        let all = languagePacks.flatMap { pack in pack.languages.map { LanguageChoice(id: $0, pack: pack) } }
        return Language.allCases.flatMap { language in
            [language.rawValue, Self.compactCode(language.rawValue)].compactMap { code in all.first { $0.id == code } }
        }
    }

    /// Ticks or unticks a language; its large and small models exclude each other.
    func toggle(_ choice: LanguageChoice) {
        if selection.contains(choice.id) {
            selection.remove(choice.id)
        } else {
            selection = selection.filter { Self.language(of: $0) != Self.language(of: choice.id) }.union([choice.id])
        }
    }

    /// Language packs in catalog order (core is not selectable).
    var languagePacks: [PackSpec] { catalog.packs.filter { !$0.languages.isEmpty } }
    var requiredPacks: [PackSpec] { catalog.packs.filter(\.required) }

    // MARK: Status

    /// Present as development models (symlinks at models/<path>), not installed by the downloader.
    func isDevelopmentInstall(_ id: String) -> Bool {
        guard installed.packs[id] == nil, let spec = catalog.pack(id) else { return false }
        let literal = spec.files.filter { !$0.contains("*") }
        return !literal.isEmpty && literal.allSatisfy {
            FileManager.default.fileExists(atPath: ModelLocator.modelsDirectory.appending(path: $0).path)
        }
    }

    /// Installed for this app. A pack an older app installed for Core AI (`RuntimeMigration.isLegacy`) holds no model
    /// this app can load: it counts as not installed until its Core ML files replace it.
    func isInstalled(_ id: String) -> Bool {
        installed.packs[id].map { !RuntimeMigration.isLegacy($0) } ?? isDevelopmentInstall(id)
    }

    func updateAvailable(_ id: String) -> Bool {
        guard let entry = installed.packs[id], !RuntimeMigration.isLegacy(entry),
              let pack = manifest?.installable(id) else { return false }
        return entry.version != pack.version
    }

    var updates: [String] { catalog.packs.map(\.id).filter(updateAvailable) }

    /// Size on disk once installed (manifest; catalog estimate before it loads).
    func installedSize(_ id: String) -> Int64 {
        manifest?.installable(id)?.installedBytes ?? catalog.pack(id)?.approxBytes ?? 0
    }

    /// The manifest is loaded, so sizes are exact.
    var sizesAreExact: Bool { manifest != nil }

    // MARK: Plan

    /// Packs wanted for `languages` (required ones included), minus those present as development models.
    func wantedPacks(_ languages: Set<String>) -> Set<String> {
        catalog.packIDs(for: languages).filter { !isDevelopmentInstall($0) }
    }

    func plan(_ languages: Set<String>) -> InstallPlan? {
        guard let manifest else { return nil }
        return InstallPlan.compute(manifest: manifest, wanted: wantedPacks(languages), installed: installed,
                                   appVersion: configuration.appVersion)
    }

    /// Download size of the selection before the manifest is loaded (catalog estimates).
    func estimatedDownload(_ languages: Set<String>) -> Int64 {
        if let plan = plan(languages) { return plan.downloadBytes }
        return wantedPacks(languages).filter { !isInstalled($0) }.compactMap { catalog.pack($0)?.approxBytes }.reduce(0, +)
    }

    /// Disk use of the selection once installed.
    func totalSize(_ languages: Set<String>) -> Int64 {
        catalog.packIDs(for: languages).map(installedSize).reduce(0, +)
    }

    // MARK: Actions

    /// Loads the signed manifest (no-op while loading or already loaded, unless `force`).
    func refresh(force: Bool = false) async {
        #if DEBUG
        if isPreview { return }
        #endif
        reloadInstalled()
        guard unavailableReason == nil else {
            manifestState = .failed(unavailableReason ?? "")
            return
        }
        guard force || (manifestState != .loading && manifest == nil) else { return }
        manifestState = .loading
        do {
            manifest = try await downloader.fetchManifest()
            manifestState = .loaded
        } catch {
            deliveryLog.error("manifest: \(String(describing: error), privacy: .public)")
            manifestState = .failed(error.localizedDescription)
        }
    }

    /// Background check (`PackUpdater`): the signed manifest, without touching the screen's loading or error state.
    /// nil when it can't be fetched (offline, refused); the reason is only logged.
    func checkManifest() async -> PackManifest? {
        reloadInstalled()
        guard unavailableReason == nil else { return nil }
        #if DEBUG
        if isPreview { return nil }
        #endif
        do {
            let fetched = try await downloader.fetchManifest()
            manifest = fetched
            manifestState = .loaded
            return fetched
        } catch {
            deliveryLog.info("background manifest check: \(String(describing: error), privacy: .public)")
            return nil
        }
    }

    /// Installs, updates and removes packs to match `selection`, or runs `fixed` (a runtime migration) instead.
    /// `keepInstalled`: install and update only; packs outside the selection stay on disk.
    func apply(_ fixed: InstallPlan? = nil, keepInstalled: Bool = false) {
        guard run == nil else { return }
        activity = .running
        notice = nil
        isBackgroundRun = false
        activeDownloader = downloader
        run = Task {
            defer { run = nil }
            if manifest == nil { await refresh() }
            guard var plan = fixed ?? plan(selection) else {
                activity = .failed(manifestState.failureText ?? DeliveryError.offline.localizedDescription)
                return
            }
            if keepInstalled { plan.removals = [] }
            if let (id, minimum) = plan.blocked.first {
                activity = .failed(DeliveryError.requiresAppUpdate(pack: id, minimum: minimum).localizedDescription)
                return
            }
            for step in plan.steps { stages[step.id] = .waiting }
            replacing = Set(plan.steps.filter { $0.kind != .install }.map(\.id))
            if !plan.steps.isEmpty {
                // A resumed run keeps its packs (and the bytes already counted); a new one starts over.
                let steps = plan.steps.map { RunStep(id: $0.id, bytes: $0.downloadBytes) }
                if runComplete || !Set(steps.map(\.id)).isSubset(of: Set(runSteps.map(\.id))) { runSteps = steps }
                runComplete = false
            }
            do {
                // An update installed from here also waits for the running dictation or call to end before its files
                // are swapped (`PackUpdater.canSwapNow`).
                try await install(plan, with: downloader)
                runComplete = true
                activity = .idle
                notice = nil
            } catch DeliveryError.paused {
                activity = .paused
            } catch DeliveryError.cancelled {
                activity = .idle
                resetRun()
            } catch {
                deliveryLog.error("apply: \(String(describing: error), privacy: .public)")
                PerfRecorder.shared.recordError(error, area: "delivery")
                activity = .failed(error.localizedDescription)
            }
            reloadInstalled()
            if !plan.isEmpty { NotificationCenter.default.post(name: .modelPacksChanged, object: nil) }
        }
    }

    // MARK: Removal

    /// Language packs on this Mac, in catalog order.
    var installedLanguagePacks: [PackSpec] { languagePacks.filter { isInstalled($0.id) } }

    /// A downloaded language pack may go while another one is left for dictation and nothing is being downloaded.
    func canRemove(_ id: String) -> Bool {
        installed.packs[id] != nil && installedLanguagePacks.contains { $0.id != id } && run == nil && activity != .paused
    }

    /// Size on disk of an installed pack.
    func diskSize(_ id: String) -> Int64 { installed.packs[id]?.installedBytes ?? installedSize(id) }

    /// Deletes a downloaded pack and unticks its languages. If none stays ticked, the first language left on this Mac
    /// is, so that dictation has a model. Files go only between sessions (`swapGate`); dictation then moves to another
    /// model by itself (`modelPacksChanged`).
    func remove(_ pack: PackSpec) async throws {
        while !(await Self.swapGate()) { try await Task.sleep(for: .milliseconds(300)) }
        guard canRemove(pack.id) else { return }
        try await downloader.remove(pack.id)
        var left = selection.subtracting(pack.languages)
        if !languageChoices.contains(where: { left.contains($0.id) && $0.pack.id != pack.id && isInstalled($0.pack.id) }),
           let next = languageChoices.first(where: { $0.pack.id != pack.id && isInstalled($0.pack.id) }) {
            left.insert(next.id)
        }
        selection = left
        reloadInstalled()
        CoreMLRunner.forgetShared() // a pack downloaded again must not be served from the deleted files
        deliveryLog.info("removed pack \(pack.id, privacy: .public)")
        postPacksChanged()
    }

    // MARK: Runtime migration

    /// Some installed packs hold only Core AI files, installed by an app up to 0.2.3 on macOS 27 (`RuntimeMigration`).
    /// This app cannot load them: dictation waits for their Core ML variant.
    var needsRuntimeMigration: Bool { !RuntimeMigration.legacyPacks(installed).isEmpty }

    /// Downloads the Core ML variant of the packs an older app installed for Core AI, as a visible run: the setup
    /// progress (menu, onboarding) shows the download, then the recognizer's preparation for the Neural Engine. Each
    /// pack's new directory replaces the old one, which deletes the Core AI files. Not during first-run setup (its own
    /// run installs the right files), nor while another run owns the downloader.
    func migrateRuntimeIfNeeded() async {
        reloadInstalled()
        guard run == nil, activity != .paused, needsRuntimeMigration else { return }
        guard let manifest = await checkManifest(), run == nil else { return }
        let plan = RuntimeMigration.plan(manifest: manifest, installed: installed, appVersion: configuration.appVersion)
        deliveryLog.info("runtime migration: \(plan.steps.map(\.id), privacy: .public), blocked \(plan.blocked.keys.sorted(), privacy: .public)")
        guard !plan.steps.isEmpty || !plan.blocked.isEmpty else { return }
        apply(plan)
    }

    /// At launch: removes what Core AI left for this app, unused since 0.2.5: its specialization cache
    /// (`~/Library/Caches/coreai-cache/<OS build>/<bundle ID>`, 1 GB and more; only this bundle ID's directories, never
    /// the shared or system caches) and the AOT load markers (`~/Library/Caches/Soroka/aot-guard`). Nothing to do on
    /// later launches.
    static func removeCoreAILeftovers() {
        guard let bundleID = Bundle.main.bundleIdentifier, bundleID.hasPrefix("com.grshn.soroka") else { return }
        Task.detached(priority: .utility) {
            for directory in RuntimeMigration.coreAILeftovers(caches: URL.cachesDirectory, bundleID: bundleID) {
                do {
                    try FileManager.default.removeItem(at: directory)
                    deliveryLog.info("Core AI leftovers removed: \(directory.lastPathComponent, privacy: .public)")
                } catch {
                    deliveryLog.error("Core AI leftovers: \(String(describing: error), privacy: .public)")
                }
            }
        }
    }

    /// Downloads and installs updates of installed packs in the background (`PackUpdater`): the same resume, verify and
    /// atomic install as `apply()`, through the downloader that refuses expensive and constrained networks. Settings
    /// shows the per-pack progress (with Pause and Cancel); the setup progress, menu and onboarding don't. Files are
    /// swapped only between sessions (`swapGate`); afterwards one `modelPacksChanged` lists the replaced packs.
    func applyInBackground(_ plan: InstallPlan) async -> BackgroundOutcome {
        guard run == nil, activity != .paused, !plan.steps.isEmpty else { return .busy }
        activity = .running
        notice = nil
        isBackgroundRun = true
        pausedByUpdater = false
        activeDownloader = backgroundDownloader
        replacing = Set(plan.steps.map(\.id))
        for step in plan.steps { stages[step.id] = .waiting }
        let downloader = backgroundDownloader
        let work = Task { () -> BackgroundOutcome in
            do {
                try await install(plan, with: downloader)
                return .installed
            } catch DeliveryError.paused {
                return .paused
            } catch DeliveryError.cancelled {
                return .cancelled
            } catch DeliveryError.restrictedNetwork {
                return .restrictedNetwork
            } catch {
                deliveryLog.error("background update: \(String(describing: error), privacy: .public)")
                if (error as? DeliveryError) != .offline { PerfRecorder.shared.recordError(error, area: "delivery") }
                return .failed
            }
        }
        run = Task { _ = await work.value }
        let outcome = await work.value
        run = nil
        isBackgroundRun = false
        notice = nil
        if outcome == .paused, !pausedByUpdater {
            activity = .paused // the user's Pause in Settings: their Continue resumes it
        } else {
            activity = .idle
            resetRun(steps: false) // background runs don't count setup steps: the last foreground run keeps its own
        }
        reloadInstalled()
        if outcome == .installed { postPacksChanged(replaced: plan.steps.map(\.id)) }
        return outcome
    }

    /// `PackUpdater`: a call or Low Power Mode began while a background update downloads; the bytes stay for later.
    func pauseForUpdater() {
        guard isBackgroundRun else { return }
        pausedByUpdater = true
        let downloader = activeDownloader
        Task { await downloader.pause() }
    }

    func pause() {
        let downloader = activeDownloader
        Task { await downloader.pause() }
    }

    func cancel() {
        if activity == .paused {
            activity = .idle
            resetRun()
        }
        let downloader = activeDownloader
        Task { await downloader.cancel() }
    }

    /// Asked by the downloader before an update replaces installed files: only between sessions.
    static let swapGate: @Sendable () async -> Bool = { await PackUpdater.canSwapNow() }

    /// Runs `plan` on `downloader` (foreground or background); its events update the progress here. An update's files
    /// are swapped only between sessions (`swapGate`).
    private func install(_ plan: InstallPlan, with downloader: ModelDownloader) async throws {
        try await downloader.apply(plan, events: { event in
            Task { @MainActor in Self.shared.handle(event) }
        }, canSwap: Self.swapGate)
    }

    /// What is installed now and the free space left on the models volume.
    private func reloadInstalled() {
        installed = InstalledPacks.load(from: ModelLocator.modelsDirectory)
        freeBytes = Self.freeSpace()
    }

    /// Clears the per-pack progress of a cancelled or finished run; `steps`: also the setup progress's packs.
    private func resetRun(steps: Bool = true) {
        progress = [:]
        stages = [:]
        if steps { runSteps = [] }
    }

    /// Engines and routes rebuild; replaced packs also drop the shared runners loaded from their old files.
    private func postPacksChanged(replaced: [String] = []) {
        if !replaced.isEmpty { CoreMLRunner.forgetShared() }
        NotificationCenter.default.post(name: .modelPacksChanged, object: nil,
                                        userInfo: replaced.isEmpty ? nil : [Self.replacedPacksKey: replaced])
    }

    private func handle(_ event: DeliveryEvent) {
        switch event {
        case .started(let pack, _): stages[pack] = .downloading
        case .progress(let value):
            progress[value.packID] = value
            if value.bytesPerSecond > 1 { measuredRate = value.bytesPerSecond }
        case .retrying(_, let attempt, let delay, let reason):
            let wait = Duration.seconds(delay.rounded(.up)).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated))
            notice = "\(reason) " + String(localized: "Повторная попытка \(attempt) через \(wait)…", comment: "Download retry: attempt number, then the wait, e.g. «4 s»")
        case .extracting(let pack):
            stages[pack] = .extracting
            notice = nil
        case .installed(let pack, _):
            stages[pack] = .installed
            reloadInstalled()
            // A background run announces its packs once, at the end.
            if !isBackgroundRun { postPacksChanged(replaced: replacing.contains(pack) ? [pack] : []) }
        case .removed:
            reloadInstalled()
        }
    }

    static func freeSpace() -> Int64? {
        var url = ModelLocator.modelsDirectory
        while !FileManager.default.fileExists(atPath: url.path), url.pathComponents.count > 1 { url.deleteLastPathComponent() }
        return (try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage
    }
}

#if DEBUG
extension ModelDelivery {
    /// Previews: a delivery frozen in one state (no network; `refresh()` does nothing). `progress` and `stages` are
    /// keyed by pack id (`catalog.packs`).
    static func preview(activity: Activity, stages: [String: Stage] = [:], progress: [String: DownloadProgress] = [:],
                        notice: String? = nil, manifestState: ManifestState = .idle, freeBytes: Int64? = nil,
                        runSteps: [(id: String, bytes: Int64)] = []) -> ModelDelivery {
        let delivery = ModelDelivery()
        delivery.isPreview = true
        delivery.activity = activity
        delivery.stages = stages
        delivery.progress = progress
        delivery.runSteps = runSteps.map { RunStep(id: $0.id, bytes: $0.bytes) }
        delivery.measuredRate = progress.values.map(\.bytesPerSecond).max().flatMap { $0 > 1 ? $0 : nil }
        delivery.notice = notice
        delivery.manifestState = manifestState
        delivery.freeBytes = freeBytes
        return delivery
    }
}
#endif

extension ModelDelivery.ManifestState {
    var failureText: String? {
        if case .failed(let text) = self { text } else { nil }
    }
}
