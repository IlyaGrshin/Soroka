import Foundation
import Observation
import os
import ServiceManagement

private let loginLog = Logger(subsystem: "com.grshn.soroka", category: "login-item")

/// Settings → Диктовка → «Открывать Soroka при входе в систему»: the app itself as a login item (`SMAppService.mainApp`,
/// listed in System Settings → Основные → Объекты входа). The switch shows the system's real status, so turning it off
/// in System Settings shows up here.
///
/// On by default: once onboarding is completed, Soroka registers itself one time unless the user already chose
/// (`SettingsKey.launchAtLoginChosen`). Soroka Dev registers only from the switch: a Dev build opening at login would
/// quit the release app.
@MainActor @Observable final class LaunchAtLogin {
    static let shared = LaunchAtLogin()

    private(set) var status: SMAppService.Status
    /// The last register/unregister error (already localized by the system), shown under the switch.
    private(set) var error: String?

    /// The switch: on when registered, including while macOS waits for the user's approval.
    var isOn: Bool { status == .enabled || status == .requiresApproval }

    /// macOS asks the user to allow the login item in System Settings.
    var needsApproval: Bool { status == .requiresApproval }

    @ObservationIgnored private var observer: NSObjectProtocol?

    private init() {
        status = SMAppService.mainApp.status
    }

    func refresh() {
        status = SMAppService.mainApp.status
    }

    /// The user flipped the switch.
    func set(_ on: Bool) {
        UserDefaults.standard.set(true, forKey: SettingsKey.launchAtLoginChosen)
        apply(on)
    }

    func openLoginItemsSettings() {
        SMAppService.openSystemSettingsLoginItems()
    }

    /// At launch: the default (on) once onboarding is completed, now or later in this session.
    func start() {
        #if !DEBUG
        guard observer == nil else { return }
        if !enableByDefaultIfNeeded() {
            observer = NotificationCenter.default.addObserver(forName: UserDefaults.didChangeNotification, object: nil,
                                                              queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, self.enableByDefaultIfNeeded(), let observer = self.observer else { return }
                    NotificationCenter.default.removeObserver(observer)
                    self.observer = nil
                }
            }
        }
        #endif
    }

    /// Registers once after onboarding unless the user already chose. Returns true when nothing is left to do.
    @discardableResult
    private func enableByDefaultIfNeeded() -> Bool {
        let defaults = UserDefaults.standard
        if defaults.bool(forKey: SettingsKey.launchAtLoginChosen) { return true }
        guard defaults.bool(forKey: SettingsKey.onboardingCompleted) else { return false }
        defaults.set(true, forKey: SettingsKey.launchAtLoginChosen)
        apply(true)
        return true
    }

    private func apply(_ on: Bool) {
        refresh()
        guard on != isOn else { return }
        do {
            if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
            error = nil
        } catch {
            loginLog.error("login item \(on ? "register" : "unregister", privacy: .public) failed: \(error.localizedDescription, privacy: .public)")
            self.error = error.localizedDescription
        }
        refresh()
    }
}
