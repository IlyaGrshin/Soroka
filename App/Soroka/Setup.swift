import AppKit
import AVFoundation
import SorokaInference
import SorokaInput

/// Persistent keys for settings shared between the app, onboarding and the Settings window.
enum SettingsKey {
    static let onboardingCompleted = "onboardingCompleted"
    static let dictationEngine = "dictationEngine"
    static let removeFillers = "removeFillers"
    /// Insert stable words while the user is still speaking (default on; off: each phrase goes in at its pause).
    static let liveInsertion = "liveInsertion"
    static let turnDetection = "turnDetection"
    static let turnThreshold = "turnThreshold"
    static let captionsEnabled = "captionsEnabled"
    /// Live captions language ("auto" — detected per speaker, default | "ru" | "en"), read by the captions pipeline.
    static let captionsLanguage = "captionsLanguage"
    /// Captions panel lets clicks through to the window below (then it cannot be moved or resized).
    static let captionsClickThrough = "captionsClickThrough"
    /// Captions text size: `CaptionsTextSize` raw value.
    static let captionsTextSize = "captionsTextSize"
    /// Live speaker labels in captions: "embedding" (pyannote segmentation + WeSpeaker online clustering, default)
    /// | "lseend" (LS-EEND streaming EEND, smoothed).
    static let liveDiarizer = "liveDiarizer"
    static let autoStartCallRecording = "autoStartCallRecording"
    /// Set once the user asked for system audio access (macOS reports no status for it).
    static let systemAudioRequested = "systemAudioRequested"
    /// The user confirmed they granted system audio recording (macOS reports no status for it).
    static let systemAudioConfirmed = "systemAudioConfirmed"
    /// The user confirmed "Press 🌐 key to → Do Nothing" when the preference can't be read.
    static let fnKeyConfirmed = "fnKeyConfirmed"
    /// Microphone between dictations: `MicKeepWarm` raw value.
    static let micKeepWarm = "micKeepWarm"

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            dictationEngine: DictationEngineChoice.auto.rawValue,
            removeFillers: true,
            liveInsertion: true,
            turnDetection: false,
            turnThreshold: Float(0.7),
            captionsEnabled: true,
            captionsLanguage: "auto",
            captionsClickThrough: true,
            captionsTextSize: "medium",
            liveDiarizer: "nemotron",
            micKeepWarm: MicKeepWarm.off.rawValue,
        ])
    }
}

/// How long the microphone stays on after a dictation. A running input keeps the system's microphone indicator lit,
/// but starts captures instantly and with ~0.3 s of audio from before Fn was pressed.
enum MicKeepWarm: String, CaseIterable, Identifiable {
    case off, minute, always

    var id: String { rawValue }

    var title: String {
        switch self {
        case .off: "Выключать сразу"
        case .minute: "Держать включённым 1 минуту"
        case .always: "Всегда включён"
        }
    }

    var duration: Duration? {
        switch self {
        case .off: .seconds(1)
        case .minute: .seconds(60)
        case .always: nil
        }
    }

    static var current: MicKeepWarm {
        UserDefaults.standard.string(forKey: SettingsKey.micKeepWarm).flatMap(Self.init(rawValue:)) ?? .off
    }
}

/// Dictation engines selectable in Settings (`dictationEngine` user default).
enum DictationEngineChoice: String, CaseIterable, Identifiable {
    /// The routing table (`routing.json`): best installed model for the current power, heat and memory.
    case auto
    case gigaAMRNNT = "gigaam-rnnt"
    case gigaAMCTC = "gigaam"
    case parakeet = "parakeet"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .auto: "Авто"
        case .gigaAMRNNT: "GigaAM v3 RNN-T"
        case .gigaAMCTC: "GigaAM v3 CTC"
        case .parakeet: "Parakeet Ultra"
        }
    }

    var detail: String {
        switch self {
        case .auto: "По таблице маршрутизации: лучшая установленная модель с учётом питания, нагрева и памяти"
        case .gigaAMRNNT: "Лучшее качество для русского, поддерживает словарь"
        case .gigaAMCTC: "Быстрее, без словаря"
        case .parakeet: "Русский и английский в одной модели"
        }
    }

    var isInstalled: Bool {
        switch self {
        case .auto: Routing.route(.dictation, .ru) != nil
        case .gigaAMRNNT: ModelLocator.gigaAMRNNT() != nil
        case .gigaAMCTC: ModelLocator.gigaAM() != nil
        case .parakeet: ModelLocator.parakeetUltra() != nil
        }
    }

    static var current: DictationEngineChoice {
        UserDefaults.standard.string(forKey: SettingsKey.dictationEngine).flatMap(Self.init(rawValue:)) ?? .auto
    }

    /// Dictation runs GigaAM e2e_rnnt (the only model with vocabulary boosting), chosen or routed.
    static var usesRNNT: Bool {
        effective == .gigaAMRNNT || (effective == .auto && Routing.route(.dictation, .ru)?.choice.engine == "gigaam_v3_e2e_rnnt")
    }

    /// The chosen engine, or the first installed one when the chosen pack is missing.
    static var effective: DictationEngineChoice {
        current.isInstalled ? current : (allCases.first(where: \.isInstalled) ?? current)
    }
}

/// An installable model pack, as found by `ModelLocator`.
struct ModelPack: Identifiable, Sendable {
    let id: String
    let name: String
    let purpose: String
    /// Files/directories that make up the installed pack (empty = not installed).
    let urls: [URL]
    /// Needed for dictation to work at all (at least one recognizer must be installed).
    let isRecognizer: Bool

    var isInstalled: Bool { !urls.isEmpty }

    /// All packs the app knows about, installed or not.
    static func all() -> [ModelPack] {
        let rnnt = ModelLocator.gigaAMRNNT().map { [$0, ModelLocator.modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused")] } ?? []
        return [
            ModelPack(id: "gigaam-rnnt", name: "GigaAM v3 RNN-T", purpose: "Диктовка по-русски (по умолчанию)",
                      urls: rnnt.filter { FileManager.default.fileExists(atPath: $0.path) }, isRecognizer: true),
            ModelPack(id: "gigaam-ctc", name: "GigaAM v3 CTC", purpose: "Диктовка по-русски, быстрый вариант",
                      urls: ModelLocator.gigaAM().map { [$0.url] } ?? [], isRecognizer: true),
            ModelPack(id: "parakeet-ultra", name: "Parakeet Ultra", purpose: "Русский и английский, расшифровка звонков",
                      urls: ModelLocator.parakeetUltra().map { [$0.url] } ?? [], isRecognizer: true),
            ModelPack(id: "parakeet-unified", name: "Parakeet Unified EN", purpose: "Живые субтитры звонков",
                      urls: ModelLocator.parakeetUnified().map { ParakeetEngine.Assets.resolve($0.url).all } ?? [],
                      isRecognizer: false),
            ModelPack(id: "silero", name: "Silero VAD", purpose: "Определение речи и пауз",
                      urls: ModelLocator.sileroVAD().map { [$0] } ?? [], isRecognizer: false),
            ModelPack(id: "smart-turn", name: "Smart Turn v3.2", purpose: "Смысловой конец фразы",
                      urls: ModelLocator.smartTurn().map { [$0] } ?? [], isRecognizer: false),
            ModelPack(id: "pyannote", name: "pyannote", purpose: "Разделение собеседников после звонка",
                      urls: ModelLocator.pyannoteDirectory().map { [$0] } ?? [], isRecognizer: false),
            ModelPack(id: "ls-eend", name: "LS-EEND", purpose: "Смена говорящего в субтитрах",
                      urls: ModelLocator.lsEEND().map { [$0.directory] } ?? [], isRecognizer: false),
        ]
    }

    static var hasDictationModel: Bool { DictationEngineChoice.allCases.contains(where: \.isInstalled) }

    /// Size on disk (follows the development symlinks). Walks the files — call off the main thread.
    func sizeOnDisk() -> Int64 {
        urls.reduce(0) { $0 + Self.size(of: $1.resolvingSymlinksInPath()) }
    }

    static func size(of url: URL) -> Int64 {
        let keys: [URLResourceKey] = [.totalFileAllocatedSizeKey, .isRegularFileKey]
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else { return 0 }
        guard isDirectory.boolValue else {
            return Int64((try? url.resourceValues(forKeys: Set(keys)).totalFileAllocatedSize) ?? 0)
        }
        var total: Int64 = 0
        let files = FileManager.default.enumerator(at: url, includingPropertiesForKeys: keys)
        while let file = files?.nextObject() as? URL {
            guard let values = try? file.resourceValues(forKeys: Set(keys)), values.isRegularFile == true else { continue }
            total += Int64(values.totalFileAllocatedSize ?? 0)
        }
        return total
    }
}

/// Deep links into System Settings.
enum SystemSettingsPane {
    case microphone, inputMonitoring, accessibility, systemAudio, keyboard

    var url: URL {
        let string = switch self {
        case .microphone: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        case .inputMonitoring: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
        case .accessibility: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        // "Screen & System Audio Recording" (its "System Audio Recording Only" list is where Soroka appears).
        case .systemAudio: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
        case .keyboard: "x-apple.systempreferences:com.apple.Keyboard-Settings.extension"
        }
        return URL(string: string)!
    }

    @MainActor func open() { NSWorkspace.shared.open(url) }
}

/// Permission state read without prompting.
enum Permissions {
    enum Microphone { case notDetermined, denied, granted }

    static var microphone: Microphone {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: .granted
        case .notDetermined: .notDetermined
        default: .denied
        }
    }

    static var inputMonitoring: Bool { FnKeyMonitor.hasPermission }
    static var accessibility: Bool { TextInserter.hasAccessibilityPermission }

    /// System Settings → Keyboard → "Press 🌐 key to" (`com.apple.HIToolbox AppleFnUsageType`, 0 = Do Nothing).
    /// `nil` when the key is absent: on macOS 27 choosing "Do Nothing" removes it, so absence can't be told apart
    /// from an untouched default — the user confirms it instead (`SettingsKey.fnKeyConfirmed`).
    static var fnKeyUsage: Int? {
        CFPreferencesAppSynchronize("com.apple.HIToolbox" as CFString)
        let value = CFPreferencesCopyAppValue("AppleFnUsageType" as CFString, "com.apple.HIToolbox" as CFString)
        return (value as? NSNumber)?.intValue
    }

    static var fnKeyDoesNothing: Bool {
        switch fnKeyUsage {
        case 0?: true
        case nil: UserDefaults.standard.bool(forKey: SettingsKey.fnKeyConfirmed)
        default: false // explicitly set to emoji / input source / dictation
        }
    }
}

extension Int64 {
    var fileSize: String { ByteCountFormatter.string(fromByteCount: self, countStyle: .file) }
}
