import Foundation
import Observation
import SorokaAudio

/// Settings → Звук → «Микрофон»: automatic (the system's input, the Mac's own while Bluetooth headphones are it) or
/// one chosen microphone, recorded while it is connected (`MicSource.ranking`); disconnected, or the Mac's own with the
/// lid closed: automatic again until it is back. The menu lists the Mac's own, wired and Bluetooth microphones
/// (`MicHAL.selectableInputs`: not virtual inputs or an iPhone). The choice is kept by UID with its last name, so a
/// disconnected one still shows as chosen.
@MainActor @Observable
final class MicChoice {
    /// The same microphone by UID (its name may have changed since it was chosen).
    struct Mic: Identifiable, Hashable {
        var id: String { uid }
        let uid: String
        let name: String

        static func == (lhs: Self, rhs: Self) -> Bool { lhs.uid == rhs.uid }
        func hash(into hasher: inout Hasher) { hasher.combine(uid) }
    }

    static let shared = MicChoice()

    /// nil: automatic.
    var chosen: Mic? {
        didSet {
            guard chosen != oldValue else { return }
            UserDefaults.standard.set(chosen.map { ["uid": $0.uid, "name": $0.name] }, forKey: SettingsKey.micChoice)
            onChange?()
        }
    }
    /// Connected microphones (refreshed while `watch` runs).
    private(set) var connected: [Mic] = []
    /// The choice changed: apply it to the microphone (`AppModel.applyMicPreference`).
    var onChange: (() -> Void)?
    private var stopWatching: (@Sendable () -> Void)?

    private init() {
        let saved = UserDefaults.standard.dictionary(forKey: SettingsKey.micChoice) as? [String: String]
        chosen = saved?["uid"].map { Mic(uid: $0, name: saved?["name"] ?? $0) }
    }

    /// What `MicSource.ranking` gets.
    var ranking: [String]? { chosen.map { [$0.uid] } }

    var chosenIsConnected: Bool { chosen.map { mic in connected.contains { $0.uid == mic.uid } } ?? true }

    /// Follows microphones being connected and disconnected (while Settings is open).
    func watch() {
        guard stopWatching == nil else { return }
        stopWatching = MicHAL.watchDevices { Task { @MainActor in Self.shared.refresh() } }
        refresh()
    }

    func stopWatchingDevices() {
        stopWatching?()
        stopWatching = nil
    }

    func refresh() {
        connected = MicHAL.selectableInputs().map { Mic(uid: $0.uid, name: Self.shortName($0.name)) }
    }

    /// The device's name without the word «Microphone» / «Микрофон» («MacBook Air Microphone» → «MacBook Air»): the
    /// row is called «Микрофон» already, and the menu is as wide as its longest item.
    static func shortName(_ name: String) -> String {
        let short = name.replacingOccurrences(of: #"(?i)\b(microphone|микрофон)\b"#, with: "", options: .regularExpression)
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return short.isEmpty ? name : short
    }
}
