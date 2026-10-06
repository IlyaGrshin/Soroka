import Foundation
import os

/// The app was `com.soroka.app` before it became `com.grshn.soroka`. On the first launch under the new identifier,
/// settings (onboarding completed, vocabulary, engine choice, captions, dev flags…) are copied from the old defaults
/// domain so nothing has to be set up again. Files live at path-based locations (`~/Library/Application Support/Soroka`,
/// `Soroka-Dev`) and need no migration. TCC grants (microphone, Input Monitoring, Accessibility, system audio) are keyed
/// to the bundle identifier and cannot be carried over — onboarding asks for them once more.
enum LegacyDefaults {
    static let legacyDomain = "com.soroka.app"
    /// Set in the new domain once migration ran (or found nothing), so it never runs twice.
    static let migratedKey = "migratedFromLegacyDomain"

    private static let log = Logger(subsystem: "com.grshn.soroka", category: "migration")

    /// Copies every key from the old domain when the new domain has none of its own. Safe to call on every launch.
    static func migrateIfNeeded(defaults: UserDefaults = .standard, bundleID: String? = Bundle.main.bundleIdentifier) {
        guard let bundleID, bundleID != legacyDomain else { return }
        let current = defaults.persistentDomain(forName: bundleID) ?? [:]
        guard current[migratedKey] == nil else { return }
        let copied = current.isEmpty ? copyLegacy(into: defaults) : 0
        defaults.set(true, forKey: migratedKey)
        if copied > 0 { log.info("copied \(copied) settings from \(legacyDomain, privacy: .public)") }
    }

    /// Reads the old app's preferences through CFPreferences (works for any app id of the same user, unsandboxed).
    private static func copyLegacy(into defaults: UserDefaults) -> Int {
        let app = legacyDomain as CFString
        guard let keys = CFPreferencesCopyKeyList(app, kCFPreferencesCurrentUser, kCFPreferencesAnyHost) as? [String],
              !keys.isEmpty,
              let values = CFPreferencesCopyMultiple(keys as CFArray, app, kCFPreferencesCurrentUser,
                                                    kCFPreferencesAnyHost) as? [String: Any]
        else { return 0 }
        for (key, value) in values { defaults.set(value, forKey: key) }
        return values.count
    }
}
