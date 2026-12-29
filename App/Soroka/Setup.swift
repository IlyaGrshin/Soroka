import AppKit
import AVFoundation
import SorokaAudio
import SorokaCore
import SorokaInput

/// Persistent keys for settings shared between the app, onboarding and the Settings window.
enum SettingsKey {
    static let onboardingCompleted = "onboardingCompleted"
    static let dictationEngine = "dictationEngine"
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
    /// Turn other apps' sound down while the dictation key is held (default on).
    static let duckOutput = "duckOutput"
    /// Carry out «новая строка», «новый пункт», «открой кавычки»… (`VoiceCommands`, default on).
    static let voiceCommands = "voiceCommands"
    /// Motion in Soroka (default on; off: as macOS «Уменьшить движение», which counts too: `ReduceMotion`).
    static let animation = "animation"
    /// Dictation language, a `Language` code; absent: Russian if installed, else the first installed one (`DictationLanguage`).
    static let dictationLanguage = "dictationLanguage"
    /// No icon in the menu bar (default off); opening Soroka again shows Settings (`AppDelegate`).
    static let hideMenuBarIcon = "hideMenuBarIcon"
    /// The microphone chosen in Settings → Звук → «Микрофон»: `["uid": …, "name": …]`; absent: automatic
    /// (`MicChoice`).
    static let micChoice = "micChoice"
    /// Microphone between dictations: `MicKeepWarm` raw value.
    static let micKeepWarm = "micKeepWarm"
    /// Dictated text keeps its punctuation (default on; off: `TextStyle.punctuation`).
    static let punctuation = "punctuation"
    /// Sentences start with a capital letter (default on; off: `TextStyle.capitalization`).
    static let capitalization = "capitalization"
    /// The user flipped «Открывать Soroka при входе в систему», or Soroka already turned it on by default
    /// (`LaunchAtLogin`): the default is never applied again.
    static let launchAtLoginChosen = "launchAtLoginChosen"
    /// Set once the Accessibility / Input Monitoring prompt was shown: later requests open System Settings instead.
    static let accessibilityRequested = "accessibilityRequested"
    static let inputMonitoringRequested = "inputMonitoringRequested"
    /// Live text every ~0.3 s (absent: the dictation route's choice, else on); `defaults write` only, NO → 1 s partials.
    static let streamingPartials = "streamingPartials"
    /// RU captions hop in seconds, overriding the `captions/ru` route; `defaults write` only.
    static let captionsHop = "captionsHop"
    /// Diagnostic: tap a browser's audio processes by bundle ID instead of all system audio; `defaults write` only.
    static let captionsBundleTap = "captionsBundleTap"

    // `Vocabulary`: own terms (one per line), own replacements («from → to», one per line), terms from the edited
    // field, learning from corrections and the learned pairs, the built-in list and the built-in entries switched off.
    static let vocabularyTerms = "vocabularyTerms"
    static let vocabularyReplacements = "vocabularyReplacements"
    static let vocabularyFieldText = "vocabularyFieldText"
    static let vocabularyLearnFromCorrections = "vocabularyLearnFromCorrections"
    static let vocabularyLearned = "vocabularyLearned"
    /// Snippets: `[["phrase": …, "text": …]]` (`Vocabulary.snippets`).
    static let vocabularySnippets = "vocabularySnippets"
    static let vocabularyBuiltin = "vocabularyBuiltin"
    static let vocabularyBuiltinOff = "vocabularyBuiltinOff"

    #if DEBUG
    // Soroka Dev launch arguments (argument domain, nothing stored) and `defaults write` switches.
    static let debugOpenSettings = "debugOpenSettings"
    static let debugOpenDevSettings = "debugOpenDevSettings"
    static let debugOpenVocabulary = "debugOpenVocabulary"
    static let onboardingDebugStep = "onboardingDebugStep"
    static let overlayDemo = "overlayDemo"
    static let overlayDemoInsert = "overlayDemoInsert"
    /// `-debugOpenOverlayDemo 1`: the overlay demo window opens at launch.
    static let debugOpenOverlayDemo = "debugOpenOverlayDemo"
    #endif

    /// The registered defaults (`registerDefaults`). `@AppStorage` initial values use the same constants, so each
    /// default is written once.
    enum Default {
        static let dictationEngine = DictationEngineChoice.auto.rawValue
        static let punctuation = true
        static let capitalization = true
        static let liveInsertion = true
        static let duckOutput = true
        static let voiceCommands = true
        static let animation = true
        static let hideMenuBarIcon = false
        static let turnDetection = false
        static let turnThreshold = 0.7
        static let turnTextCue = false
        static let captionsEnabled = true
        static let captionsLanguage = "auto"
        static let captionsClickThrough = true
        static let captionsTextSize = "medium"
        static let micKeepWarm = MicKeepWarm.off.rawValue
        static let dictationKey = DictationKey.fn.rawValue
    }

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            dictationEngine: Default.dictationEngine,
            punctuation: Default.punctuation,
            capitalization: Default.capitalization,
            liveInsertion: Default.liveInsertion,
            duckOutput: Default.duckOutput,
            voiceCommands: Default.voiceCommands,
            animation: Default.animation,
            hideMenuBarIcon: Default.hideMenuBarIcon,
            turnDetection: Default.turnDetection,
            turnThreshold: Float(Default.turnThreshold),
            turnTextCue: Default.turnTextCue,
            captionsEnabled: Default.captionsEnabled,
            captionsLanguage: Default.captionsLanguage,
            captionsClickThrough: Default.captionsClickThrough,
            captionsTextSize: Default.captionsTextSize,
            micKeepWarm: Default.micKeepWarm,
            dictationKey: Default.dictationKey,
        ])
    }
}

extension DictationKey: Identifiable {
    public var id: String { rawValue }

    /// The key on its own: the caption under the onboarding key cap and the Settings picker item.
    var caption: String {
        switch self {
        case .fn: "Fn"
        case .rightOption: String(localized: "Правый ⌥", comment: "Dictation key caption under the key cap")
        case .rightCommand: String(localized: "Правый ⌘", comment: "Dictation key caption under the key cap")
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
        case .rightOption, .rightCommand:
            if AccessibilityGrant.isProtectionOverride {
                String(localized: "Хватает доступа «Обход защиты системы и приложений», «Мониторинг ввода» не нужен.")
            } else {
                String(localized: "Хватает Универсального доступа, «Мониторинг ввода» не нужен.")
            }
        }
    }

    static var current: DictationKey {
        UserDefaults.standard.string(forKey: SettingsKey.dictationKey).flatMap(Self.init(rawValue:)) ?? .fn
    }
}

/// Parts of the app that ship. Calls (recording, live captions, call detection, the archive) stay in Soroka Dev until
/// they are good enough (2026-10-21): Release shows nothing of them and starts none of their work.
enum Features {
    #if DEBUG
    static let calls = true
    #else
    static let calls = false
    #endif
}

/// One honest sentence per permission: what Soroka uses it for and what it never does. Release shows only the system
/// audio one (the access prompt); the developer settings add the others. The Info.plist usage descriptions in
/// project.yml repeat the microphone and system audio lines.
enum PermissionCopy {
    static let systemAudio = String(localized: "Soroka слышит собеседников через звук выбранного приложения, только пока идёт запись или субтитры, и не сохраняет звук.")
}

extension MicSource {
    /// Settings → Диктовка → «Микрофон», for dictation and «Я» in calls.
    @MainActor func applyPreference() {
        // Bluetooth headphones as the input: record from the Mac (AirPods give no sound for a short phrase, plan.md
        // «AirPods…»); chosen in «Микрофон», they are recorded.
        preferBuiltIn = true
        ranking = MicChoice.shared.ranking
    }
}

/// How long the microphone stays on after a dictation. A running input keeps the system's microphone indicator lit,
/// but starts captures instantly and with ~0.3 s of audio from before Fn was pressed.
enum MicKeepWarm: String, CaseIterable, Identifiable {
    case off, minute, always

    var id: String { rawValue }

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

/// Dictation engines selectable in the developer settings (`dictationEngine` user default).
enum DictationEngineChoice: String, CaseIterable, Identifiable {
    /// The routing table (`routing.json`): best installed model for the current power, heat and memory.
    case auto
    case gigaAMRNNT = "gigaam-rnnt"

    var id: String { rawValue }

    var isInstalled: Bool {
        switch self {
        case .auto: Routing.dictationRoute() != nil
        case .gigaAMRNNT: ModelLocator.gigaAMRNNT() != nil
        }
    }

    static var current: Self {
        UserDefaults.standard.string(forKey: SettingsKey.dictationEngine).flatMap(Self.init(rawValue:)) ?? .auto
    }

    /// Dictation runs GigaAM e2e_rnnt (the only model with vocabulary boosting), chosen or routed.
    static var usesRNNT: Bool {
        effective == .gigaAMRNNT || (effective == .auto && Routing.dictationRoute()?.choice.engine == "gigaam_v3_e2e_rnnt")
    }

    /// The chosen engine, or the first installed one when the chosen pack is missing.
    static var effective: Self {
        current.isInstalled ? current : (allCases.first(where: \.isInstalled) ?? current)
    }
}

/// The dictation language chosen in Settings → Языки (`dictationLanguage` user default; absent: automatic).
enum DictationLanguage {
    static var current: Language? {
        get { UserDefaults.standard.string(forKey: SettingsKey.dictationLanguage).flatMap(Language.init(rawValue:)) }
        set { UserDefaults.standard.set(newValue?.rawValue, forKey: SettingsKey.dictationLanguage) }
    }

    private static var codes: [String] { UserDefaults.standard.stringArray(forKey: ModelDelivery.languagesKey) ?? Array(ModelLocator.installedLanguages) }

    /// The small model of `language` is ticked instead of the large one.
    static func prefersCompact(_ language: Language) -> Bool { codes.contains(ModelDelivery.compactCode(language.rawValue)) }

    /// Languages ticked in Settings or onboarding, in `Language` order (a language counts with either of its models).
    static var ticked: [Language] {
        let ticked = Set(codes.map(ModelDelivery.language(of:)))
        return Language.allCases.filter { ticked.contains($0.rawValue) }
    }
}

/// Installed models (the list with sizes is in the developer settings → Модели, `ModelPackFiles`).
enum ModelPack {
    static var hasDictationModel: Bool { DictationEngineChoice.allCases.contains(where: \.isInstalled) }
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

/// Where the Accessibility grant lives. macOS 27.3 renamed its list «Обход защиты системы и приложений» and puts two
/// warning sheets in front of it; «Универсальный доступ» there is a new list only for designated assistive apps.
/// `Privacy_Accessibility` still opens the renamed list.
enum AccessibilityGrant {
    static let isProtectionOverride: Bool = {
        if #available(macOS 27.3, *) { return true }
        return false
    }()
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
    /// «0 байт» / «0 bytes», not «Zero kB».
    var fileSize: String { formatted(.byteCount(style: .file, spellsOutZero: false)) }
}

/// The app's own name as the user sees it: "Soroka", or "Soroka Dev" in Debug builds (`CFBundleDisplayName`,
/// project.yml), so titles always say which build is running. Prose that mentions the product keeps "Soroka".
enum AppInfo {
    static let name = Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String ?? "Soroka"

    /// `CFBundleShortVersionString` («0.2.5»), nil when missing.
    static let shortVersion = infoString("CFBundleShortVersionString")
    /// `CFBundleVersion` (the build number), nil when missing.
    static let build = infoString("CFBundleVersion")

    /// «0.2.5 (42)»: the marketing version and the build.
    static var version: String { "\(shortVersion ?? "—") (\(build ?? "—"))" }

    /// Host of the model packs and the technical metrics (`SorokaModelsURL`, project.yml). Not configured →
    /// "about:blank": every request is refused before it is made (https only).
    static let modelsURL = infoString("SorokaModelsURL").flatMap(URL.init(string:)) ?? URL(string: "about:blank")!
    /// Ed25519 public key of the signed model manifest (`SorokaManifestPublicKey`); empty when not configured.
    static let manifestPublicKey = infoString("SorokaManifestPublicKey").flatMap { Data(base64Encoded: $0) } ?? Data()

    private static func infoString(_ key: String) -> String? { Bundle.main.infoDictionary?[key] as? String }
}

extension Double {
    /// Whole milliseconds with the unit in the UI language: «240 мс» / «240 ms».
    var millisecondsText: String {
        Measurement(value: rounded(), unit: UnitDuration.milliseconds)
            .formatted(.measurement(width: .abbreviated, usage: .asProvided, numberFormatStyle: .number.precision(.fractionLength(0))))
    }
}
