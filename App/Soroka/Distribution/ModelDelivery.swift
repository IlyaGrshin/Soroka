import Foundation
import Observation
import os
import Security
import SorokaDelivery
import SorokaInference
import SorokaMetrics

private let deliveryLog = Logger(subsystem: "com.grshn.soroka", category: "delivery")

extension Notification.Name {
    /// Model packs were installed or removed: engines and routes should be rebuilt.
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
/// The only network requests are the manifest (when the Languages step or Settings → Модели is shown, or on "Проверить")
/// and the pack archives the user chose — all to `SorokaModelsURL`, without identifiers.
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

    /// UserDefaults: selected languages ("ru", "en").
    static let languagesKey = "modelLanguages"

    let catalog = ModelLocator.catalog
    let configuration: ModelDownloader.Configuration
    private let downloader: ModelDownloader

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
        let info = Bundle.main.infoDictionary ?? [:]
        // No host configured → "about:blank": every request is refused before it is made (https only).
        let base = (info["SorokaModelsURL"] as? String).flatMap(URL.init(string:)) ?? URL(string: "about:blank")!
        let publicKey = (info["SorokaManifestPublicKey"] as? String).flatMap { Data(base64Encoded: $0) } ?? Data()
        let version = info["CFBundleShortVersionString"] as? String ?? "0"
        var configuration = ModelDownloader.Configuration(
            baseURL: base, hmacKey: NestCredentials.hmacKey, packKey: NestCredentials.packKey,
            manifestPublicKey: publicKey, appVersion: version, modelsDirectory: ModelLocator.modelsDirectory,
            architecture: ModelRuntime.deviceArchitectureName)
        // macOS 26 (Core ML): the packs' `.mlmodelc` variants where the manifest has them.
        configuration.runtime = ModelRuntime.active == .coreML ? ModelRuntime.Kind.coreML.rawValue : nil
        self.configuration = configuration
        downloader = ModelDownloader(configuration: configuration)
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

    /// Language packs in catalog order (core is not selectable).
    var languagePacks: [PackSpec] { catalog.packs.filter { !$0.languages.isEmpty } }
    var requiredPacks: [PackSpec] { catalog.packs.filter(\.required) }

    // MARK: Status

    /// Present as development models (symlinks at models/<path>), not installed by the downloader.
    func isDevelopmentInstall(_ id: String) -> Bool {
        guard installed.packs[id] == nil, let spec = catalog.pack(id)?.forRuntime(configuration.runtime) else { return false }
        let literal = spec.files.filter { !$0.contains("*") }
        return !literal.isEmpty && literal.allSatisfy {
            FileManager.default.fileExists(atPath: ModelLocator.modelsDirectory.appending(path: $0).path)
        }
    }

    func isInstalled(_ id: String) -> Bool { installed.packs[id] != nil || isDevelopmentInstall(id) }

    func updateAvailable(_ id: String) -> Bool {
        guard let entry = installed.packs[id], let pack = manifest?.pack(id, runtime: configuration.runtime) else { return false }
        if entry.version != pack.version { return true }
        if let addOn = pack.addOn(for: configuration.architecture) { return entry.addOnVersion != addOn.version }
        return false
    }

    var updates: [String] { catalog.packs.map(\.id).filter(updateAvailable) }

    /// Size on disk once installed (manifest, with this Mac's add-on; catalog estimate before it loads).
    func installedSize(_ id: String) -> Int64 {
        if let pack = manifest?.pack(id, runtime: configuration.runtime) {
            return pack.installedBytes + (pack.addOn(for: configuration.architecture)?.installedBytes ?? 0)
        }
        return catalog.pack(id)?.forRuntime(configuration.runtime).approxBytes ?? 0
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
                                   architecture: configuration.architecture, appVersion: configuration.appVersion,
                                   runtime: configuration.runtime)
    }

    /// Download size of the selection before the manifest is loaded (catalog estimates).
    func estimatedDownload(_ languages: Set<String>) -> Int64 {
        if let plan = plan(languages) { return plan.downloadBytes }
        return wantedPacks(languages).filter { installed.packs[$0] == nil }
            .compactMap { catalog.pack($0)?.forRuntime(configuration.runtime).approxBytes }.reduce(0, +)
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
        installed = InstalledPacks.load(from: ModelLocator.modelsDirectory)
        freeBytes = Self.freeSpace()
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

    /// Installs, updates and removes packs to match `selection`.
    func apply() {
        guard run == nil else { return }
        activity = .running
        notice = nil
        run = Task {
            defer { run = nil }
            if manifest == nil { await refresh() }
            guard let plan = plan(selection) else {
                activity = .failed(manifestState.failureText ?? DeliveryError.offline.localizedDescription)
                return
            }
            if let (id, minimum) = plan.blocked.first {
                activity = .failed(DeliveryError.requiresAppUpdate(pack: id, minimum: minimum).localizedDescription)
                return
            }
            for step in plan.steps { stages[step.id] = .waiting }
            if !plan.steps.isEmpty {
                // A resumed run keeps its packs (and the bytes already counted); a new one starts over.
                let steps = plan.steps.map { RunStep(id: $0.id, bytes: $0.downloadBytes) }
                if runComplete || !Set(steps.map(\.id)).isSubset(of: Set(runSteps.map(\.id))) { runSteps = steps }
                runComplete = false
            }
            do {
                try await downloader.apply(plan) { event in
                    Task { @MainActor in Self.shared.handle(event) }
                }
                runComplete = true
                activity = .idle
                notice = nil
            } catch DeliveryError.paused {
                activity = .paused
            } catch DeliveryError.cancelled {
                activity = .idle
                progress = [:]
                stages = [:]
                runSteps = []
            } catch {
                deliveryLog.error("apply: \(String(describing: error), privacy: .public)")
                PerfRecorder.shared.recordError(error, area: "delivery")
                activity = .failed(error.localizedDescription)
            }
            installed = InstalledPacks.load(from: ModelLocator.modelsDirectory)
            freeBytes = Self.freeSpace()
            if !plan.isEmpty { NotificationCenter.default.post(name: .modelPacksChanged, object: nil) }
        }
    }

    func pause() { Task { await downloader.pause() } }

    func cancel() {
        if activity == .paused {
            activity = .idle
            progress = [:]
            stages = [:]
            runSteps = []
        }
        Task { await downloader.cancel() }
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
            installed = InstalledPacks.load(from: ModelLocator.modelsDirectory)
            NotificationCenter.default.post(name: .modelPacksChanged, object: nil)
        case .removed:
            installed = InstalledPacks.load(from: ModelLocator.modelsDirectory)
        }
    }

    private static func freeSpace() -> Int64? {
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
