import AppKit
import AVFoundation
import SorokaAudio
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
    /// End of phrase also from the hypothesis text (. ? ! / comma, «и», «на»…), fused with Smart Turn. Off by default.
    static let turnTextCue = "turnTextCue"
    static let captionsEnabled = "captionsEnabled"
    /// Live captions language ("auto" — detected per speaker, default | "ru" | "en"), read by the captions pipeline.
    static let captionsLanguage = "captionsLanguage"
    /// Captions panel lets clicks through to the window below (then it cannot be moved or resized).
    static let captionsClickThrough = "captionsClickThrough"
    /// Captions text size: `CaptionsTextSize` raw value.
    static let captionsTextSize = "captionsTextSize"
    static let autoStartCallRecording = "autoStartCallRecording"
    /// Set once the user asked for system audio access (macOS reports no status for it).
    static let systemAudioRequested = "systemAudioRequested"
    /// System audio recording is known to work: the user confirmed it, or a capture delivered sound
    /// (macOS reports no status for it).
    static let systemAudioConfirmed = "systemAudioConfirmed"
    /// The last capture delivered only silence for `SystemAudioCheck.silenceLimit`: access was probably denied.
    static let systemAudioSilent = "systemAudioSilent"
    /// Push-to-talk key: `DictationKey` raw value ("fn" default, "rightOption", "rightCommand").
    static let dictationKey = "dictationKey"
    /// The user confirmed "Press 🌐 key to → Do Nothing" when the preference can't be read.
    static let fnKeyConfirmed = "fnKeyConfirmed"
    /// Microphone between dictations: `MicKeepWarm` raw value.
    static let micKeepWarm = "micKeepWarm"
    /// Dictated text keeps its punctuation (default on; off: `TextStyle.punctuation`).
    static let punctuation = "punctuation"
    /// Sentences start with a capital letter (default on; off: `TextStyle.capitalization`).
    static let capitalization = "capitalization"
    /// The user flipped «Открывать Soroka при входе в систему», or Soroka already turned it on by default
    /// (`LaunchAtLogin`): the default is never applied again.
    static let launchAtLoginChosen = "launchAtLoginChosen"

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            dictationEngine: DictationEngineChoice.auto.rawValue,
            removeFillers: true,
            punctuation: true,
            capitalization: true,
            liveInsertion: true,
            turnDetection: false,
            turnThreshold: Float(0.7),
            turnTextCue: false,
            captionsEnabled: true,
            captionsLanguage: "auto",
            captionsClickThrough: true,
            captionsTextSize: "medium",
            micKeepWarm: MicKeepWarm.off.rawValue,
            dictationKey: DictationKey.fn.rawValue,
        ])
    }
}

extension DictationKey: Identifiable {
    public var id: String { rawValue }

    /// Picker title.
    var title: String {
        switch self {
        case .fn: "Fn (🌐)"
        case .rightOption: String(localized: "Правый ⌥ (Option)", comment: "Dictation key picker item")
        case .rightCommand: String(localized: "Правый ⌘ (Command)", comment: "Dictation key picker item")
        }
    }

    /// The key inside a sentence: «Удерживайте \(name) и говорите».
    var name: String {
        switch self {
        case .fn: "Fn"
        case .rightOption: String(localized: "правый ⌥", comment: "Dictation key inside a sentence: «Hold right ⌥ and speak»")
        case .rightCommand: String(localized: "правый ⌘", comment: "Dictation key inside a sentence: «Hold right ⌘ and speak»")
        }
    }

    /// What the choice costs in permissions.
    var detail: String {
        switch self {
        case .fn: String(localized: "Нужен доступ «Мониторинг ввода» и настройка клавиши 🌐.")
        case .rightOption, .rightCommand: String(localized: "Хватает Универсального доступа, «Мониторинг ввода» не нужен.")
        }
    }

    static var current: DictationKey {
        UserDefaults.standard.string(forKey: SettingsKey.dictationKey).flatMap(Self.init(rawValue:)) ?? .fn
    }
}

/// One honest sentence per permission: what Soroka uses it for and what it never does. Shared by onboarding and
/// Settings; the Info.plist usage descriptions in project.yml repeat the microphone and system audio lines.
enum PermissionCopy {
    static let microphone = String(localized: "Soroka включает микрофон, только пока вы держите клавишу диктовки или записываете звонок, и не сохраняет звук.")
    static let inputMonitoring = String(localized: "Soroka реагирует только на клавишу Fn и не видит, что вы печатаете.")

    static func accessibility(_ key: DictationKey) -> String {
        let insert = String(localized: "Soroka вставляет текст туда, где стоит курсор, и читает только поле, в которое вы диктуете.")
        return key.needsInputMonitoring ? insert
            : insert + " " + String(localized: "Через этот же доступ Soroka замечает нажатие клавиши \(key.name) и не видит, что вы печатаете.", comment: "The argument is the dictation key, e.g. «right ⌥»")
    }

    static let systemAudio = String(localized: "Soroka слышит собеседников через звук выбранного приложения, только пока идёт запись или субтитры, и не сохраняет звук.")
}

/// How long the microphone stays on after a dictation. A running input keeps the system's microphone indicator lit,
/// but starts captures instantly and with ~0.3 s of audio from before Fn was pressed.
enum MicKeepWarm: String, CaseIterable, Identifiable {
    case off, minute, always

    var id: String { rawValue }

    var title: String {
        switch self {
        case .off: String(localized: "Выключать сразу", comment: "Microphone between dictations")
        case .minute: String(localized: "Держать включённым 1 минуту", comment: "Microphone between dictations")
        case .always: String(localized: "Всегда включён", comment: "Microphone between dictations")
        }
    }

    var duration: Duration? {
        switch self {
        case .off: .seconds(1)
        case .minute: .seconds(60)
        case .always: nil
        }
    }

    static var current: Self {
        UserDefaults.standard.string(forKey: SettingsKey.micKeepWarm).flatMap(Self.init(rawValue:)) ?? .off
    }
}

extension MicSource.Backend {
    /// The microphone backend: `MicSource.Backend.default`, or a hidden override for experiments
    /// (`defaults write com.grshn.soroka.dev micBackend avengine|avengine-input|auhal`, read at launch).
    static var configured: Self {
        UserDefaults.standard.string(forKey: "micBackend").flatMap(Self.init(rawValue:)) ?? .default
    }
}

/// Dictation engines selectable in Settings (`dictationEngine` user default).
enum DictationEngineChoice: String, CaseIterable, Identifiable {
    /// The routing table (`routing.json`): best installed model for the current power, heat and memory.
    case auto
    case gigaAMRNNT = "gigaam-rnnt"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .auto: String(localized: "Авто", comment: "Automatic choice (model, language)")
        case .gigaAMRNNT: "GigaAM v3 RNN-T"
        }
    }

    var detail: String {
        switch self {
        case .auto: String(localized: "По таблице маршрутизации: лучшая установленная модель с учётом питания, нагрева и памяти")
        case .gigaAMRNNT: String(localized: "Русская модель без маршрутизации, поддерживает словарь")
        }
    }

    var isInstalled: Bool {
        switch self {
        case .auto: Routing.route(.dictation, .ru) != nil || Routing.route(.dictation, .en) != nil
        case .gigaAMRNNT: ModelLocator.gigaAMRNNT() != nil
        }
    }

    static var current: Self {
        UserDefaults.standard.string(forKey: SettingsKey.dictationEngine).flatMap(Self.init(rawValue:)) ?? .auto
    }

    /// Dictation runs GigaAM e2e_rnnt (the only model with vocabulary boosting), chosen or routed.
    static var usesRNNT: Bool {
        effective == .gigaAMRNNT || (effective == .auto && Routing.route(.dictation, .ru)?.choice.engine == "gigaam_v3_e2e_rnnt")
    }

    /// The chosen engine, or the first installed one when the chosen pack is missing.
    static var effective: Self {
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

    var isInstalled: Bool { !urls.isEmpty }

    /// All packs the app knows about, installed or not.
    static func all() -> [Self] {
        let rnnt = ModelLocator.gigaAMRNNT().map { [$0, ModelLocator.gigaAMRNNTFused] } ?? []
        let nemotron = [ModelLocator.nemotronDiarizationStep(),
                        ModelLocator.nemotronOfflineDiarization().map { $0.appending(path: ModelLocator.nemotronOfflineFile) }]
            .compactMap(\.self)
        return [
            Self(id: "gigaam-rnnt", name: "GigaAM v3 RNN-T", purpose: String(localized: "Русский: диктовка, субтитры, звонки"),
                      urls: rnnt.filter { FileManager.default.fileExists(atPath: $0.path) }),
            Self(id: "parakeet-unified", name: "Parakeet Unified EN", purpose: String(localized: "Английский: диктовка, субтитры, звонки"),
                      urls: ModelLocator.parakeetUnified().map { ParakeetEngine.Assets.resolve($0.url).all } ?? []),
            Self(id: "nemotron-diar", name: "Nemotron 3 Diarization", purpose: String(localized: "Собеседники в субтитрах и после звонка"),
                      urls: nemotron),
            Self(id: "silero", name: "Silero VAD", purpose: String(localized: "Определение речи и пауз"),
                      urls: ModelLocator.sileroVAD().map { [$0] } ?? []),
            Self(id: "smart-turn", name: "Smart Turn v3.2", purpose: String(localized: "Смысловой конец фразы"),
                      urls: ModelLocator.smartTurn().map { [$0] } ?? []),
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

    /// System audio recording has no status API: what Soroka knows from its own requests and captures.
    /// `.silent`: the last capture got only silence (`SettingsKey.systemAudioSilent`); `.granted`: a capture got
    /// sound (`systemAudioConfirmed`); `.requested`: asked, answer unknown.
    enum SystemAudio { case notRequested, requested, granted, silent }

    static var fnKeyDoesNothing: Bool {
        switch fnKeyUsage {
        case 0?: true
        case nil: UserDefaults.standard.bool(forKey: SettingsKey.fnKeyConfirmed)
        default: false // explicitly set to emoji / input source / dictation
        }
    }
}

extension Permissions.SystemAudio {
    var state: SetupState {
        switch self {
        case .granted: .done
        case .silent: .missing
        case .requested: .unknown
        case .notRequested: .optional
        }
    }

    var text: String {
        switch self {
        case .granted: String(localized: "Разрешено", comment: "Permission status")
        case .silent: String(localized: "Звук не поступает", comment: "System audio permission status")
        case .requested: String(localized: "Запрошено", comment: "Permission status")
        case .notRequested: String(localized: "Soroka спросит при первой записи", comment: "System audio permission status")
        }
    }
}

extension Int64 {
    /// «0 байт» / «0 bytes», not «Zero kB».
    var fileSize: String { formatted(.byteCount(style: .file, spellsOutZero: false)) }
}

/// The app's own name as the user sees it: "Soroka", or "Soroka Dev" in Debug builds (`CFBundleDisplayName`,
/// project.yml), so titles always say which build is running. Prose that mentions the product keeps "Soroka".
enum AppInfo {
    static let name = Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String ?? "Soroka"

    /// «0.2.5 (42)»: the marketing version and the build.
    static var version: String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "—"
        let build = info?["CFBundleVersion"] as? String ?? "—"
        return "\(short) (\(build))"
    }
}

extension Double {
    /// Whole milliseconds with the unit in the UI language: «240 мс» / «240 ms».
    var millisecondsText: String {
        Measurement(value: rounded(), unit: UnitDuration.milliseconds)
            .formatted(.measurement(width: .abbreviated, usage: .asProvided, numberFormatStyle: .number.precision(.fractionLength(0))))
    }
}
