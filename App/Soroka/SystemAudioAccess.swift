import AppKit
import SorokaAudio

/// System audio recording ("Screen & System Audio Recording → System Audio Recording Only"), asked for just in time:
/// the first time the user starts captions or a call recording. macOS has no status API for it, so Soroka asks with
/// a short tap, then learns the answer from the first capture: any sound means granted, nothing but digital silence
/// for `silenceLimit` most likely means denied.
@MainActor
enum SystemAudioAccess {
    /// How long a capture may stay digitally silent before Soroka suggests checking the permission.
    static let silenceLimit: Duration = .seconds(20)

    static var wasRequested: Bool { UserDefaults.standard.bool(forKey: SettingsKey.systemAudioRequested) }

    /// The system prompt appears on the first capture; a 0.3 s tap of all system audio makes macOS ask now.
    static func request() async {
        UserDefaults.standard.set(true, forKey: SettingsKey.systemAudioRequested)
        let tap = ProcessTapCapture(processIDs: [])
        guard (try? await tap.startCapture()) != nil else { return }
        try? await Task.sleep(for: .milliseconds(300))
        await tap.stopCapture()
    }

    /// First captions or recording: explains why, then lets macOS ask. Returns false if the user chose «Не сейчас».
    /// Later calls return true at once (macOS remembers the answer; a denial shows up as silence).
    static func ensureRequested(for purpose: Purpose) async -> Bool {
        guard !wasRequested else { return true }
        NSApp.activate()
        let alert = NSAlert()
        alert.messageText = String(localized: "Доступ к звуку приложений", comment: "Alert title before the system audio permission prompt")
        alert.informativeText = purpose.reason + "\n\n" + PermissionCopy.systemAudio
            + "\n\n" + String(localized: "Сейчас macOS спросит разрешение. Нажмите «Разрешить».", comment: "«Allow» is the button in the macOS permission prompt")
        alert.icon = NSImage(systemSymbolName: "speaker.wave.2", accessibilityDescription: nil)
        alert.addButton(withTitle: String(localized: "Продолжить"))
        alert.addButton(withTitle: String(localized: "Не сейчас"))
        guard alert.runModal() == .alertFirstButtonReturn else { return false }
        await request()
        return true
    }

    enum Purpose {
        case captions, recording

        var reason: String {
            switch self {
            case .captions: String(localized: "Чтобы показывать субтитры, Soroka слушает звук приложения, которое вы выбрали.")
            case .recording: String(localized: "Чтобы расшифровать собеседников, Soroka слушает звук приложения звонка.")
            }
        }
    }

    /// Watches a capture: any sound marks the permission as working, digital silence for `silenceLimit` marks it as
    /// probably denied (`SettingsKey.systemAudioSilent`). Reads only sample magnitudes; nothing is stored.
    /// Cancel the returned task when the capture stops early (a short capture is not judged).
    static func watch(_ chunks: AsyncStream<AudioChunk>,
                      onChange: @escaping @MainActor @Sendable (Bool) -> Void) -> Task<Void, Never> {
        let state = WatchState()
        // Not cancelled with the watcher: its tee branch must be drained until the capture finishes.
        let consumer = Task.detached(priority: .utility) {
            var heard = false
            for await chunk in chunks where !heard && chunk.samples.contains(where: { abs($0) > 1e-6 }) {
                heard = true
                await MainActor.run {
                    state.heard = true
                    record(silent: false, onChange: onChange)
                }
            }
        }
        return Task { @MainActor in
            try? await Task.sleep(for: silenceLimit)
            if !Task.isCancelled, !state.heard { record(silent: true, onChange: onChange) }
            await consumer.value // drains its branch of the tee until the capture finishes
        }
    }

    @MainActor private final class WatchState { var heard = false }

    private static func record(silent: Bool, onChange: @MainActor (Bool) -> Void) {
        let defaults = UserDefaults.standard
        defaults.set(silent, forKey: SettingsKey.systemAudioSilent)
        if !silent { defaults.set(true, forKey: SettingsKey.systemAudioConfirmed) }
        onChange(silent)
    }
}
