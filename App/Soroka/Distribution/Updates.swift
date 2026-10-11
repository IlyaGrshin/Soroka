import Foundation
import Observation
import Sparkle

/// Sparkle 2 updates: a daily background check of the appcast (Info.plist `SUScheduledCheckInterval`), a manual
/// "Проверить обновления…", and an optional beta channel. No system profile is sent (`SUEnableSystemProfiling` NO);
/// the request carries only the app version, as part of the User-Agent.
///
/// The updater runs only in Release builds with a real feed and EdDSA key. Until the update host and the Sparkle key
/// exist (`SOROKA_HOST_DOMAIN` and `SPARKLE_PUBLIC_ED_KEY` in project.yml, see Tools/RELEASE.md) nothing connects anywhere and the controls are disabled.
@MainActor @Observable final class Updates: NSObject, SPUUpdaterDelegate {
    static let shared = Updates()

    static let betaChannel = "beta"
    /// UserDefaults: also offer updates tagged `<sparkle:channel>beta</sparkle:channel>`.
    static let betaKey = "updatesBeta"
    /// UserDefaults: Sparkle's own «check automatically» setting (written here only while the updater is off).
    private static let automaticChecksKey = "SUEnableAutomaticChecks"

    /// Release build with a real feed and key: the updater is running.
    let isAvailable: Bool
    /// Why updates are off (shown under the controls), nil when they work.
    let unavailableReason: String?

    @ObservationIgnored private var controller: SPUStandardUpdaterController?

    var automaticallyChecks: Bool {
        didSet {
            controller?.updater.automaticallyChecksForUpdates = automaticallyChecks
            if controller == nil { UserDefaults.standard.set(automaticallyChecks, forKey: Self.automaticChecksKey) }
        }
    }

    var beta: Bool {
        didSet {
            UserDefaults.standard.set(beta, forKey: Self.betaKey)
            // The next check (manual or scheduled) uses the new channel set; restart the cycle so it comes soon.
            controller?.updater.resetUpdateCycleAfterShortDelay()
        }
    }

    private override init() {
        let info = Bundle.main.infoDictionary ?? [:]
        let feed = (info["SUFeedURL"] as? String).flatMap(URL.init(string:))
        let key = (info["SUPublicEDKey"] as? String ?? "").trimmingCharacters(in: .whitespaces)
        // Both texts are built in every configuration, so Debug and Release extract the same String Catalog keys.
        let debugReason = String(localized: "Отладочная сборка не проверяет обновления.")
        let releaseReason: String? = if feed == nil || feed?.scheme != "https" || feed?.host()?.hasSuffix(".invalid") != false {
            String(localized: "В этой сборке не задан сервер обновлений.")
        } else if key.isEmpty {
            String(localized: "В этой сборке не задан ключ подписи обновлений.")
        } else {
            nil
        }
        #if DEBUG
        let reason: String? = debugReason
        _ = releaseReason
        #else
        let reason = releaseReason
        _ = debugReason
        #endif
        unavailableReason = reason
        isAvailable = reason == nil
        beta = UserDefaults.standard.bool(forKey: Self.betaKey)
        automaticallyChecks = UserDefaults.standard.object(forKey: Self.automaticChecksKey) as? Bool ?? true
        super.init()
        guard isAvailable else { return }
        let controller = SPUStandardUpdaterController(startingUpdater: false, updaterDelegate: self,
                                                      userDriverDelegate: nil)
        controller.updater.sendsSystemProfile = false
        controller.startUpdater()
        self.controller = controller
        automaticallyChecks = controller.updater.automaticallyChecksForUpdates
    }

    /// Called at launch so the scheduled check is armed without opening any UI.
    func start() {}

    func checkForUpdates() {
        controller?.checkForUpdates(nil)
    }

    // MARK: SPUUpdaterDelegate

    func allowedChannels(for updater: SPUUpdater) -> Set<String> {
        beta ? [Self.betaChannel] : []
    }
}
