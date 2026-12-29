import AppKit
import Observation
import os
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaInput
import SorokaMetrics
import SorokaPipelines
import SorokaRouter
import SorokaText

/// App-wide state and the push-to-talk controller.
private let log = Logger(subsystem: "com.grshn.soroka", category: "dictation")

@MainActor @Observable
final class AppModel {
    enum Phase: Equatable {
        case starting
        case needsSetup
        case ready
        case listening
        case processing
        case failed(String)
    }

    var phase: Phase = .starting {
        didSet {
            guard phase != oldValue else { return }
            log.info("phase → \(String(describing: self.phase), privacy: .public)")
            startingSince = phase == .starting ? .now : nil
            // Held from the key press (`handle(.pressed)`) until the text is in; released by any other phase.
            if phase != .listening, phase != .processing { activity.release() }
            // Sound comes back as soon as the key is up (or the dictation ends any other way).
            if phase != .listening { ducker.restore() }
        }
    }
    /// When the recognizer started loading (`phase == .starting`): the menu shows the elapsed time / ETA.
    private(set) var startingSince: Date? = .now
    var micStatus = Permissions.Microphone.notDetermined
    var micGranted: Bool { micStatus == .granted }
    var inputMonitoringGranted = false
    var accessibilityGranted = false
    var fnKeyDoesNothing = false
    var hasDictationModel = false
    /// Push-to-talk key (Settings → Диктовка, onboarding). Fn needs Input Monitoring, the right-hand modifiers only
    /// Accessibility.
    var dictationKey = DictationKey.current {
        didSet {
            guard dictationKey != oldValue else { return }
            UserDefaults.standard.set(dictationKey.rawValue, forKey: SettingsKey.dictationKey)
            applyDictationKey()
        }
    }
    var modelDescription = "—"
    var lastText = ""
    var lastLatencyMs: Double?
    /// Onboarding "try it" step: while set and Soroka is the active app, dictated text goes to `tryItText`
    /// instead of being inserted through Accessibility (AX calls into our own process from the main thread would block).
    var tryItActive = false
    var tryItText = ""
    var metrics: [String: LatencyHistogram.Summary] = [:]
    let vocabulary = Vocabulary()
    /// Reads the field back after a dictation; the user's corrections feed `vocabulary.learn`.
    private let corrections = CorrectionReadback()
    /// Dev builds: the last read-back outcomes (Settings → Словарь).
    var correctionDiagnostics: CorrectionDiagnostics { corrections.diagnostics }
    private let mic = MicSource()
    /// Turns music and videos down while the key is held (Settings → Звук).
    private let ducker = OutputDucker()
    /// No App Nap / timer coalescing while a dictation runs (key down → text inserted); nothing while idle.
    private let activity = ActivityAssertion(options: ActivityAssertion.dictation, reason: "Dictation")
    /// The previous key press (or launch): a press after `idleGap` also records `dictation.hotkey_after_idle_ms`.
    private var lastPress = Timestamp.now()
    private static let idleGap: Double = 300
    private let hotkey = FnKeyMonitor()
    private let inserter = TextInserter()
    /// Glowing caret that morphs into a bubble with the live text.
    private let overlay = CaretOverlay()
    private var engine: (any ASREngine)?
    /// The RU dictation engine when it supports phrase boosting (GigaAM e2e_rnnt).
    private var biasEngine: GigaAMRNNTEngine?
    private var pipeline: DictationPipeline?
    private var hotkeyTask: Task<Void, Never>?
    private var pressTrace: TraceContext?
    /// Inserts the dictation into the focused field while the key is held (`InsertionSession`).
    private var insertionTask: Task<InsertionSession.Summary, Never>?
    /// An engine restart requested while dictating; performed when the key is released.
    private var restartPending = false
    private var starting = false
    /// The routed dictation model (`DictationEngineChoice.auto`); its parameters set the partials per dictation.
    private(set) var dictationRoute: Route?
    /// Follows the routing conditions: a different model restarts the engine at the next safe point (between dictations).
    private var routeWatch: Task<Void, Never>?
    /// Loads Smart Turn after the recognizer and attaches it to the running pipeline (dictation never waits for it).
    private var turnAttach: Task<Void, Never>?
    /// The dictation recognizer's main asset and compute unit (`PreparationEstimates` keys), when routed.
    private(set) var dictationAsset: (file: String, unit: String)?
    /// The current dictation's settings and text recipe, read at the key press (`DictationConfig`).
    private var dictation: (settings: DictationConfig, recipe: DictationTextRecipe)?
    /// Live insertion pacing per app (measured insertion cost; pasteboard apps get bigger, rarer chunks).
    private let livePacer = LiveInsertionPacer()
    /// The microphone delivers nothing or only zeros in this dictation: the overlay says so instead of dictated text.
    private var noInputShown = false
    /// What each key event means now: start, hands-free (double press), end, cancel, or the "not ready" notice.
    private var keyFlow = DictationKeyFlow()
    /// Key events and the gesture's timers, handled strictly one by one (`listenForHotkey`).
    private var keyInputs: AsyncStream<KeyInput>.Continuation?
    private var gestureTimer: Task<Void, Never>?

    private enum KeyInput: Sendable {
        /// `queued`: when it reached the main actor (telemetry: how long the main actor and the previous key's
        /// handling held it).
        case key(HotkeyEvent, queued: Timestamp)
        /// A tap's wait for the second press ran out.
        case gapEnded
        /// A hands-free dictation reached `TapToLock.maxLocked`.
        case lockLimit
    }

    /// SF Symbol of the current state in the menu bar; nil at rest: the magpie (`MenuBarIcon`).
    var menuBarSymbol: String? {
        switch phase {
        case .listening: "waveform.circle.fill"
        case .processing: "ellipsis.circle"
        case .failed, .needsSetup: "exclamationmark.circle"
        default: nil
        }
    }

    /// Dictation can be used now (possibly on the CPU bridge while the Neural Engine model is still being prepared).
    var dictationWorks: Bool { phase == .ready || phase == .listening || phase == .processing }

    /// Required setup (permissions, a recognizer) is incomplete: dictation cannot start. Also decides at launch
    /// whether onboarding opens (`SorokaApp`).
    var setupMissing: Bool { permissionsMissing || !hasDictationModel }

    /// A permission dictation needs is missing (Input Monitoring only for the Fn key; system audio is asked when
    /// captions or a recording first start).
    var permissionsMissing: Bool {
        !micGranted || (dictationKey.needsInputMonitoring && !inputMonitoringGranted) || !accessibilityGranted
    }

    /// `autoStart: false` for previews (no permission checks, no models).
    init(autoStart: Bool = true) {
        SettingsKey.registerDefaults()
        TextInserter.capMessagingTimeouts()
        let vocabulary = vocabulary
        corrections.onCorrected = { vocabulary.learn(inserted: $0, corrected: $1) }
        guard autoStart else { return }
        Task { await start() }
        // A language pack was installed or removed: re-route and reload the recognizer (waits for the key release).
        NotificationCenter.default.addObserver(forName: .modelPacksChanged, object: nil, queue: .main) { [weak self] note in
            // Updated packs replaced files at the same paths: the recognizer, VAD and turn detector reload from them.
            let replaced = note.userInfo?[ModelDelivery.replacedPacksKey] != nil
            MainActor.assumeIsolated {
                guard let self else { return }
                self.refreshPermissions()
                // Another pack (e.g. English while Russian dictation runs) leaves dictation alone: only the new
                // models are prepared in the background. A different dictation model reloads the recognizer.
                if !replaced, self.pipeline != nil, !self.starting {
                    if self.dictationModelUnchanged { self.prepareInBackground() } else { self.dictationLanguagesChanged() }
                } else {
                    Task { await self.restartEngine() }
                }
            }
        }
    }

    /// Re-reads permission state without prompting (cheap; polled by onboarding).
    func refreshPermissions() {
        micStatus = Permissions.microphone
        inputMonitoringGranted = Permissions.inputMonitoring
        accessibilityGranted = Permissions.accessibility
        fnKeyDoesNothing = Permissions.fnKeyDoesNothing
        hasDictationModel = ModelPack.hasDictationModel
    }

    /// Polled while setup UI is visible: starts dictation as soon as the last requirement is granted.
    func refreshSetup() {
        refreshPermissions()
        guard phase == .needsSetup, !setupMissing else { return }
        if pipeline != nil { resumeHotkey() } else { Task { await start() } }
    }

    /// A setup screen's `.task`: `refreshSetup()` (then `also`) every second until the view goes away, so grants made
    /// in System Settings show up while it is open.
    func pollSetup(also: () -> Void = {}) async {
        while !Task.isCancelled {
            refreshSetup()
            also()
            try? await Task.sleep(for: .seconds(1))
        }
    }

    /// The user says «Нажатие клавиши 🌐» is already «действие не требуется»: macOS 27 drops the preference key for
    /// it, so it can't always be read back (`Permissions.fnKeyDoesNothing`).
    func confirmFnKeyDoesNothing() {
        UserDefaults.standard.set(true, forKey: SettingsKey.fnKeyConfirmed)
        refreshSetup()
    }

    /// The dictation key changed: listen to the new key, or wait for its permission (Fn: Input Monitoring).
    private func applyDictationKey() {
        refreshPermissions()
        if setupMissing {
            if permissionsMissing { hotkey.stop() } else { listenBeforeReady() }
            if phase == .ready { phase = .needsSetup }
        } else if pipeline != nil {
            resumeHotkey()
        } else if phase == .needsSetup {
            Task { await start() }
        }
    }

    /// Engine loaded, setup complete: (re)start the key listener and accept dictations.
    private func resumeHotkey() {
        do {
            try hotkey.start(key: dictationKey)
            if hotkeyTask == nil { listenForHotkey() }
            if phase == .needsSetup { phase = .ready }
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    /// Loads the engine and starts listening for the key. Never prompts: permissions are requested from onboarding.
    func start() async {
        guard !starting else { return }
        starting = true
        await load()
        starting = false
        if restartPending { await restartEngine() }
    }

    private func load() async {
        refreshPermissions()
        guard !setupMissing else {
            phase = .needsSetup
            listenBeforeReady() // models still downloading: a press says so
            return
        }
        phase = .starting
        listenBeforeReady()
        do {
            let engine = try makeEngine()
            try await prepare(engine)
            self.engine = engine
            biasEngine = engine as? GigaAMRNNTEngine
            await updateBias()
            modelDescription = engine.descriptor.variantKey
            mic.keepWarm = MicKeepWarm.current.duration
            mic.applyPreference()
            MicChoice.shared.onChange = { [weak self] in self?.applyMicPreference() }
            mic.onNoInput = { [weak self] in Task { @MainActor in self?.showNoInput() } }
            mic.onDigitalSilence = { [weak self] cause in Task { @MainActor in self?.showDigitalSilence(cause) } }
            try mic.warmUp()
            let vad = try await Routing.makeVAD()
            // Smart Turn (Settings → Диктовка) is attached once its model is ready: its first Neural Engine
            // preparation takes about a minute and dictation works without it meanwhile.
            let pipeline = DictationPipeline(engine: engine, source: mic, vad: vad)
            self.pipeline = pipeline
            // The hotkey listener survives engine restarts (its event stream has a single consumer).
            try hotkey.start(key: dictationKey) // no-op when already listening to this key
            if hotkeyTask == nil { listenForHotkey() }
            if let asset = dictationAsset, let since = startingSince {
                PreparationEstimates().recordReady(file: asset.file, unit: asset.unit, seconds: Date.now.timeIntervalSince(since))
            }
            phase = .ready
            watchRoute()
            prepareInBackground()
        } catch is CancellationError where restartPending {
            // Another language was chosen meanwhile: `start` restarts with it.
        } catch {
            PerfRecorder.shared.recordError(error, area: "engine")
            phase = .failed(error.localizedDescription)
        }
    }

    /// The routed dictation model is the one running (a pack change needs no recognizer reload).
    private var dictationModelUnchanged: Bool {
        guard DictationEngineChoice.effective == .auto, let current = dictationRoute else { return false }
        return Routing.dictationRoute()?.choice.model == current.choice.model
    }

    /// After the recognizer: the models dictation can do without for now, in `PreparationOrder` (end of phrase,
    /// the other language's recognizer, speaker labels), one at a time in the background. Starting captions or a
    /// call then finds them ready instead of waiting for the first Neural Engine compile.
    private func prepareInBackground() {
        let turnDetection = UserDefaults.standard.bool(forKey: SettingsKey.turnDetection)
        let languages = Set(ModelLocator.installedLanguages.compactMap(RouteLanguage.init(rawValue:)))
        let items = PreparationOrder.background(dictation: dictationRoute?.language ?? .ru, languages: languages,
                                                turnDetection: turnDetection)
            .filter { Features.calls || ($0.task != .captions && $0.task != .speakersLive) } // call-only models
        let dictationFiles = Set(dictationRoute?.choice.files ?? [])
        var seen = Set<URL>()
        let requests = items.compactMap { item -> ModelPrewarmRequest? in
            guard let route = Routing.route(item.task, item.language), let file = route.choice.files.first,
                  file.hasSuffix(".mlmodelc"), !dictationFiles.contains(file) else { return nil }
            let url = Routing.url(route.choice)
            guard seen.insert(url).inserted else { return nil }
            return ModelPrewarmRequest(url: url, computeUnit: Routing.computeUnit(route.choice))
        }
        _ = CoreMLRunner.prewarm(requests)
        attachTurnDetector(enabled: turnDetection)
        removeCPUBridgeLeftovers()
    }

    private var bridgeLeftoversChecked = false

    /// Once per launch: removes the CPU bridge's programs (0.4–1.2 GB per function in Core ML's cache) that
    /// an earlier run left when it quit before its recognizers reached the Neural Engine. Only functions recorded as
    /// compiled for the Neural Engine are touched; a bridge running now cleans up after itself (`CoreMLRunner`).
    private func removeCPUBridgeLeftovers() {
        guard !bridgeLeftoversChecked else { return }
        bridgeLeftoversChecked = true
        var models = Set<URL>()
        for task in [RouteTask.dictation, .captions, .postCall] {
            for language in [RouteLanguage.ru, .en] {
                guard let route = Routing.route(task, language), Routing.computeUnit(route.choice) == .neuralEngine,
                      !route.choice.files.isEmpty else { continue }
                models.insert(Routing.url(route.choice))
            }
        }
        Task.detached(priority: .utility) { [models] in
            let freed = await CoreMLRunner.removeCPUBridgeLeftovers(models: Array(models))
            if freed > 0 { log.info("CPU bridge leftovers removed: \(freed / 1_000_000, privacy: .public) MB") }
        }
    }

    /// Loads Smart Turn (waits for its prewarm above instead of compiling it twice) and hands it to the pipeline
    /// that is running then; a restart in between drops it.
    private func attachTurnDetector(enabled: Bool) {
        turnAttach?.cancel()
        turnAttach = nil
        guard enabled, let pipeline else { return }
        turnAttach = Task { [weak self] in
            if await pipeline.hasTurnDetector { return }
            do {
                guard let detector = try await Routing.makeTurnDetector(), !Task.isCancelled,
                      let self, self.pipeline === pipeline else { return }
                await pipeline.setTurnDetector(detector)
                log.info("end-of-phrase detector attached")
            } catch {
                log.error("end-of-phrase detector: \(String(describing: error), privacy: .public)")
            }
        }
    }

    /// Rebuilds the recognizer, VAD and turn detector after an engine or Smart Turn change. The microphone and
    /// the Fn listener stay up. While dictating the restart waits for the key release.
    func restartEngine() async {
        if starting || phase == .listening || phase == .processing {
            restartPending = true
            return
        }
        restartPending = false
        turnAttach?.cancel()
        turnAttach = nil
        pipeline = nil
        engine = nil
        biasEngine = nil
        modelDescription = "—"
        let began = Timestamp.now()
        await start()
        PerfRecorder.shared.record("model.restart_ms", began.milliseconds(to: .now()))
    }

    /// Dictation engine: `dictationEngine` user default ("auto" default: the routing table under the current
    /// conditions | "gigaam-rnnt").
    private func makeEngine() throws -> any ASREngine {
        let preferred = DictationEngineChoice.effective.rawValue
        dictationRoute = nil
        dictationAsset = nil
        // The chosen language, else Russian first; with only another language's pack installed, dictation runs in it.
        if preferred == "auto", let route = Routing.dictationRoute() {
            log.info("dictation route: \(route.label, privacy: .public)")
            dictationRoute = route
            if let file = route.choice.files.first {
                dictationAsset = ((file as NSString).lastPathComponent, String(describing: Routing.computeUnit(route.choice)))
            }
            return try Routing.makeASR(route.choice)
        }
        if preferred == "gigaam-rnnt", let dir = ModelLocator.gigaAMRNNT() {
            // Swift greedy decoder weights (rnnt_step_weights.f16), if linked by Tools/install_dev_models.sh.
            return try GigaAMRNNTEngine(directory: dir, encoderUnit: .neuralEngine,
                                        stepDirectory: ModelLocator.modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused"))
        }
        throw SorokaError.modelNotFound(String(localized: "распознавание, папка \(ModelLocator.modelsDirectory.path)",
                                               comment: "Detail in «Soroka can't find a model (…)»"))
    }

    /// Settings → Языки → «Язык диктовки» (nil: automatic); reloads the recognizer when the model changes.
    var dictationLanguageChoice = DictationLanguage.current {
        didSet {
            guard dictationLanguageChoice != oldValue else { return }
            DictationLanguage.current = dictationLanguageChoice
            dictationLanguagesChanged()
        }
    }

    /// A language was chosen, ticked or unticked, or its pack arrived. If dictation now runs another model, that model
    /// loads first while the current one keeps working: a load can wait minutes behind a Neural Engine compile. The
    /// latest choice wins: it drops a switch, or a start, still waiting for the previous one.
    func dictationLanguagesChanged() {
        languageSwitch?.cancel()
        languageSwitch = nil
        guard !DictationLanguage.ticked.isEmpty, !dictationModelUnchanged, let route = Routing.dictationRoute() else { return }
        if starting {
            restartPending = true
            finishLoad(loadID, .failure(CancellationError()))
            return
        }
        guard pipeline != nil else { return }
        log.info("dictation switches to: \(route.label, privacy: .public)")
        languageSwitch = Task { [weak self] in
            // A failure shows after the restart, which loads the same model again.
            let next = try? Routing.makeASR(route.choice)
            try? await next?.prepare()
            guard !Task.isCancelled, let self else { return }
            await self.restartEngine() // fast: `next` keeps the loaded model shared
            withExtendedLifetime(next) {}
        }
    }

    private var languageSwitch: Task<Void, Never>?

    /// `load` waiting for its recognizer, by number, so that a dropped one finishing late resumes nobody.
    private var loadID = 0
    private var loadWaiter: CheckedContinuation<Void, any Error>?

    /// Prepares `engine`; throws `CancellationError` at once when `dictationLanguagesChanged` drops this load.
    private func prepare(_ engine: any ASREngine) async throws {
        loadID += 1
        let id = loadID
        try await withCheckedThrowingContinuation { continuation in
            loadWaiter = continuation
            Task {
                do {
                    try await engine.prepare()
                    finishLoad(id, .success(()))
                } catch {
                    finishLoad(id, .failure(error))
                }
            }
        }
    }

    private func finishLoad(_ id: Int, _ result: Result<Void, any Error>) {
        guard id == loadID, let waiter = loadWaiter else { return }
        loadWaiter = nil
        waiter.resume(with: result)
    }

    /// The language `routeWatch` follows.
    private var routeWatchLanguage: RouteLanguage?

    /// Re-routes dictation when the conditions change (power, heat, memory): parameters apply from the next
    /// dictation, a different model restarts the engine — `restartEngine` waits for the key release.
    private func watchRoute() {
        let language = dictationRoute?.language ?? .ru
        if routeWatchLanguage != language {
            routeWatch?.cancel()
            routeWatch = nil
        }
        guard routeWatch == nil else { return }
        routeWatchLanguage = language
        let routes = Routing.dictationRouter.watch(task: .dictation, language: language,
                                          conditions: Routing.monitor.updates())
        routeWatch = Task { [weak self] in
            for await route in routes {
                guard let self, DictationEngineChoice.effective == .auto, let route, let current = self.dictationRoute else { continue }
                if route.choice.model == current.choice.model {
                    self.dictationRoute = route
                } else {
                    log.info("dictation re-route → \(route.label, privacy: .public)")
                    await self.restartEngine()
                }
            }
        }
    }

    /// Shows the system prompt the first time; once answered, only System Settings can change it.
    func requestMicrophone() async {
        if Permissions.microphone == .notDetermined {
            _ = await MicSource.requestPermission()
        } else {
            SystemSettingsPane.microphone.open()
        }
        refreshSetup()
    }

    /// Input Monitoring granted while running sometimes takes effect only after a relaunch.
    func relaunch() {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: configuration) { _, _ in
            Task { @MainActor in NSApp.terminate(nil) }
        }
    }

    /// Shows the system prompt the first time; once macOS has recorded a decision it shows nothing,
    /// so the right System Settings pane is opened instead.
    func requestInputMonitoring() {
        let firstTime = !UserDefaults.standard.bool(forKey: SettingsKey.inputMonitoringRequested)
        UserDefaults.standard.set(true, forKey: SettingsKey.inputMonitoringRequested)
        if !FnKeyMonitor.requestPermission(), !firstTime { SystemSettingsPane.inputMonitoring.open() }
        refreshPermissions()
    }

    func requestAccessibility() {
        let firstTime = !UserDefaults.standard.bool(forKey: SettingsKey.accessibilityRequested)
        UserDefaults.standard.set(true, forKey: SettingsKey.accessibilityRequested)
        TextInserter.requestAccessibilityPermission()
        if !firstTime, !TextInserter.hasAccessibilityPermission { SystemSettingsPane.accessibility.open() }
        refreshPermissions()
    }

    /// Listens to the key before the recognizer is ready, so a press explains the wait instead of doing nothing.
    private func listenBeforeReady() {
        guard !permissionsMissing else { return }
        try? hotkey.start(key: dictationKey) // a failure shows up again in `load` once the engine is up
        if hotkeyTask == nil { listenForHotkey() }
    }

    /// Overlay text for a press while dictation can't work yet: models downloading or being prepared.
    private func waitNotice() -> String? {
        let reading = SetupProgress.shared.reading(model: self, at: .now)
        let eta = ApproxDuration.text(reading?.remaining ?? 0)
        switch reading?.stage {
        case .downloading?, .unpacking?:
            return String(localized: "Скачиваю модели, диктовка заработает через \(eta)",
                          comment: "Overlay at the caret when the dictation key is pressed during the model download; «≈ 2 min»")
        case .paused?, .downloadFailed?:
            return String(localized: "Модели не скачаны. Откройте меню Soroka.",
                          comment: "Overlay at the caret when the dictation key is pressed and the download is paused or failed")
        case .preparing? where reading?.overdue == true:
            return String(localized: "Готовлю модели, это дольше обычного…",
                          comment: "Overlay at the caret when the dictation key is pressed during a slow model preparation")
        case .preparing?:
            return String(localized: "Готовлю модели, диктовка заработает через \(eta)",
                          comment: "Overlay at the caret when the dictation key is pressed during model preparation; «≈ 40 s»")
        default:
            return phase == .starting ? phase.title : nil
        }
    }

    /// The microphone stays silent even after `MicSource` rebuilt its input (seen with AirPods).
    private func showNoInput() {
        guard phase == .listening else { return }
        noInputShown = true
        overlay.warn(Self.noSoundNotice)
    }

    /// Only zeros from the microphone (`cause`), or sound again (nil): the amber notice says what to fix.
    private func showDigitalSilence(_ cause: MicSilenceCause?) {
        guard phase == .listening else { return }
        guard let cause else {
            guard noInputShown else { return }
            noInputShown = false
            overlay.clearWarning()
            return
        }
        noInputShown = true
        let permission = Permissions.microphone
        PerfRecorder.shared.record(Self.silenceMetric(cause, permission: permission), 1) // the cause only
        overlay.warn(Self.silenceNotice(cause, permission: permission))
    }

    private static func silenceMetric(_ cause: MicSilenceCause, permission: Permissions.Microphone) -> String {
        if permission != .granted { return "mic.zeros_no_permission" }
        return switch cause {
        case .muted: "mic.zeros_muted"
        case .volumeZero: "mic.zeros_volume_zero"
        case .lidClosed: "mic.zeros_lid_closed"
        case .unknown: "mic.zeros_unknown"
        }
    }

    private static var noSoundNotice: String {
        String(localized: "Микрофон не передаёт звук: смените вход",
               comment: "Overlay at the caret when the microphone delivers no audio during dictation")
    }

    private static func silenceNotice(_ cause: MicSilenceCause, permission: Permissions.Microphone) -> String {
        if permission != .granted {
            return String(localized: "Разрешите доступ к микрофону в настройках",
                          comment: "Overlay at the caret: the microphone records only silence because Soroka has no microphone permission")
        }
        return switch cause {
        case .muted:
            String(localized: "Микрофон заглушён: включите его",
                   comment: "Overlay at the caret: the input device is muted")
        case .volumeZero:
            String(localized: "Громкость входа на нуле: прибавьте её",
                   comment: "Overlay at the caret: the input volume is at zero")
        case .lidClosed:
            String(localized: "Крышка закрыта: подключите микрофон",
                   comment: "Overlay at the caret: the MacBook's lid is closed and its built-in microphone is the input")
        case .unknown:
            noSoundNotice
        }
    }

    /// Key events and the gesture's timers go through one stream, so a timer never runs in the middle of a press.
    private func listenForHotkey() {
        let (inputs, continuation) = AsyncStream<KeyInput>.makeStream(bufferingPolicy: .bufferingNewest(32))
        keyInputs = continuation
        hotkeyTask = Task { [weak self] in
            guard let events = self?.hotkey.events else { return }
            let forward = Task { for await event in events { continuation.yield(.key(event, queued: .now())) } }
            for await input in inputs {
                await self?.handle(input)
            }
            forward.cancel()
        }
    }

    private func handle(_ input: KeyInput) async {
        let now = Timestamp.now()
        let flowInput: DictationKeyFlow.Input
        switch input {
        case let .key(event, queued):
            recordKeyWait(event, queued: queued)
            if case .pressed = event, pipeline != nil {
                log.info("dictation key down (phase \(String(describing: self.phase), privacy: .public))")
            }
            flowInput = .key(event, now: now)
        case .gapEnded:
            flowInput = .gapEnded(now: now)
        case .lockLimit:
            flowInput = .lockLimit(now: now)
        }
        let context = DictationKeyFlow.Context(engineReady: pipeline != nil, ready: phase == .ready,
                                               listening: phase == .listening)
        for command in keyFlow.handle(flowInput, context, notice: { waitNotice() }) {
            await perform(command)
        }
    }

    private func perform(_ command: DictationKeyFlow.Command) async {
        switch command {
        case .showNotice(let notice):
            overlay.begin(notice: notice)
        case .dismissNotice:
            overlay.cancel()
        case let .start(pressed, callback):
            await startDictation(pressed: pressed, callback: callback)
        case .lock:
            lockDictation()
        case .end(let time):
            await endDictation(at: time)
        case .cancel:
            await cancelDictation()
        case let .schedule(timer, seconds):
            scheduleGestureTimer(timer == .gapEnded ? .gapEnded : .lockLimit, after: seconds)
        case .stopTimer:
            stopGestureTimer()
        }
    }

    /// Where a key event waited (numbers only): `dictation.hotkey_queue_ms` from the hotkey thread to the main actor (a
    /// blocked main thread), `dictation.hotkey_wait_ms` behind the previous key's handling (a slow end of dictation).
    private func recordKeyWait(_ event: HotkeyEvent, queued: Timestamp) {
        let callback: Timestamp
        switch event {
        case let .pressed(_, time), let .released(_, time): callback = time
        default: return
        }
        PerfRecorder.shared.record("dictation.hotkey_queue_ms", callback.milliseconds(to: queued))
        PerfRecorder.shared.record("dictation.hotkey_wait_ms", queued.milliseconds(to: .now()))
    }

    /// A double press: the dictation goes on without the key held, until one more press (or Esc to cancel).
    private func lockDictation() {
        PerfRecorder.shared.record("dictation.hands_free", 1)
        if !noInputShown {
            overlay.hint(String(localized: "Говорите. Чтобы закончить, нажмите \(dictationKey.name)",
                                comment: "Overlay at the caret: hands-free dictation started by a double press; «Fn», «правый ⌥»"))
        }
    }

    private func scheduleGestureTimer(_ input: KeyInput, after seconds: Double) {
        gestureTimer?.cancel()
        let inputs = keyInputs
        gestureTimer = Task {
            try? await Task.sleep(for: .seconds(seconds))
            guard !Task.isCancelled else { return }
            inputs?.yield(input)
        }
    }

    private func stopGestureTimer() {
        gestureTimer?.cancel()
        gestureTimer = nil
    }

    /// Options for one dictation: settings, the Smart Turn text cue and the dictation route.
    /// Telemetry: voice commands and snippets a dictation used (counts only; settings go once per report,
    /// `Telemetry.environment`).
    private func recordFeatureUse(commands: Int, snippets: Int) {
        for _ in 0..<commands { PerfRecorder.shared.record("dictation.voice_command", 1) }
        for _ in 0..<snippets { PerfRecorder.shared.record("dictation.snippet", 1) }
    }

    /// The routed language (English with only the EN pack).
    private var dictationLanguage: Language { dictationRoute?.language.language ?? .ru }

    /// A press with nothing running: start recording and inserting.
    private func startDictation(pressed eventTime: Timestamp, callback callbackTime: Timestamp) async {
        guard let pipeline else { return }
        activity.hold()
        // The hop from the hotkey thread to the main actor: App Nap would show up here, not in the
        // event → callback metric. Recorded separately for the first press after ≥ 5 min without one.
        let handlerTime = Timestamp.now()
        PerfRecorder.shared.record("dictation.hotkey_main_ms", callbackTime.milliseconds(to: handlerTime))
        if lastPress.milliseconds(to: eventTime) > Self.idleGap * 1_000 {
            PerfRecorder.shared.record("dictation.hotkey_after_idle_ms", eventTime.milliseconds(to: handlerTime))
        }
        lastPress = eventTime
        DevTools.shared.dictationBegan(fnDown: eventTime)
        var trace = TraceContext()
        trace.mark(.hotkeyDown, at: eventTime)
        trace.mark(.hotkeyCallback, at: callbackTime)
        pressTrace = trace
        noInputShown = false
        let settings = DictationConfig.current(language: dictationLanguage, route: dictationRoute)
        let recipe = settings.recipe(replacements: vocabulary.replacements, keepCase: vocabulary.keepCase,
                                     snippets: vocabulary.snippetExpander)
        dictation = (settings, recipe)
        await pipeline.setOptions(settings.options)
        do {
            let events = try await pipeline.begin(trace: trace)
            let inserter = inserter
            let overlay = overlay
            overlay.begin()
            if settings.duckOutput { ducker.duck(microphone: mic.device) }
            // Live insertion (Settings → Диктовка → «Вставлять текст во время речи»): stable words go into the
            // field while the key is held; each segment's commit inserts only the rest (same final text).
            let session = InsertionSession(field: DictationField(inserter: inserter, model: self), presenter: overlay,
                                           recipe: recipe, live: settings.insertsLive ? .paced : .off, pacer: livePacer,
                                           captureText: DevTools.shared.captureEnabled)
            insertionTask?.cancel() // never two consumers inserting at once
            insertionTask = Task { @MainActor in await session.run(events) }
            phase = .listening
            corrections.began(inserter, enabled: vocabulary.learnsFromCorrections)
            DevTools.shared.snapshotField(inserter)
            // Names/terms from the field being edited (the first segment is ≥ 1.5 s away). Not awaited: the key
            // release must not queue behind it, and the Accessibility read + extraction run off the main thread.
            let useFieldText = vocabulary.useFieldText
            Task { [weak self] in
                let context = useFieldText ? await Self.fieldTerms(inserter) : []
                await self?.updateBias(context: context)
            }
        } catch {
            overlay.cancel()
            DevTools.shared.dictationCancelled()
            PerfRecorder.shared.recordError(error, area: "dictation")
            phase = .failed(error.localizedDescription)
        }
    }

    /// The key let go after holding it, one more press of a hands-free dictation, or the end of a tap's wait: stop
    /// recording and insert the rest.
    private func endDictation(at eventTime: Timestamp) async {
        guard phase == .listening, let pipeline else { return }
        phase = .processing
        if noInputShown { overlay.cancel() } // the notice is not text: it must not pour into the caret
        var release = TraceContext()
        release.mark(.hotkeyUp, at: eventTime)
        DevTools.shared.fnReleased(at: eventTime)
        do {
            let result = try await pipeline.end(trace: release)
            var trace = result.trace
            // Segments were inserted as they were recognized; wait for the last one to land
            // (the overlay collapses into the caret meanwhile).
            var insertion: InsertionSession.Summary?
            let pending = insertionTask
            await overlay.finish { insertion = await pending?.value }
            let last = insertion?.lastLanded
            if let last { trace.mark(.inserted, at: Swift.max(last, trace.time(of: .postProcessed) ?? last)) } else { trace.mark(.inserted) }
            insertionTask = nil
            if last != nil { corrections.inserted(viaPasteboard: insertion?.usedPasteboard ?? false) } else { corrections.discard() }
            PerfRecorder.shared.record(trace)
            PerfRecorder.shared.record("dictation.audio_s", result.audioDuration) // telemetry: count + bucketed total
            let whole = dictation?.recipe.wholeText(result.text) ?? (text: result.text, commands: 0, snippets: 0)
            lastText = whole.text
            recordFeatureUse(commands: whole.commands, snippets: whole.snippets)
            lastLatencyMs = trace.milliseconds(.endToEnd)
            metrics = PerfRecorder.shared.snapshot()
            DevTools.shared.dictationFinished(pipeline: pipeline, engine: engine, result: result,
                                              insertedText: insertion?.insertedText ?? "",
                                              timeline: insertion?.timeline ?? DictationWordTimeline(), labels: devLabels())
        } catch {
            // The segment stream is finished; stop the insertion task so it inserts nothing more.
            insertionTask?.cancel()
            insertionTask = nil
            overlay.cancel()
            corrections.discard()
            DevTools.shared.dictationCancelled()
            PerfRecorder.shared.recordError(error, area: "dictation")
            lastText = String(localized: "Ошибка: \(error.localizedDescription)", comment: "Dictation status")
        }
        phase = .ready
        // Not awaited: the key loop stays free; a press meanwhile gets the «preparing» notice (`DictationKeyFlow`).
        if restartPending { Task { await restartEngine() } }
    }

    /// Dictation key + another key (chord), or Esc during a hands-free dictation: stop capturing. Segments already
    /// inserted stay (the app's undo removes them).
    private func cancelDictation() async {
        guard phase == .listening, let pipeline else { return }
        do {
            _ = try await pipeline.end(trace: TraceContext())
            _ = await insertionTask?.value
        } catch {
            insertionTask?.cancel()
        }
        overlay.cancel()
        corrections.discard()
        DevTools.shared.dictationCancelled()
        insertionTask = nil
        phase = .ready
        // Not awaited: the key loop stays free; a press meanwhile gets the «preparing» notice (`DictationKeyFlow`).
        if restartPending { Task { await restartEngine() } }
    }

    /// Journal labels of a dictation for the developer tools (settings that change latency; no text). Release never
    /// calls it (`DevTools.dictationFinished` takes it as an autoclosure).
    private func devLabels() -> [String: String] {
        var labels = dictation?.settings.labels ?? [:]
        labels["engine"] = modelDescription
        labels["mic_keep_warm"] = MicKeepWarm.current.rawValue
        labels["app"] = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        return labels
    }

    /// Names/terms in the focused field (Accessibility IPC to the app + extraction), off the main actor.
    @concurrent
    private nonisolated static func fieldTerms(_ inserter: TextInserter) async -> [String] {
        ContextTerms.extract(from: inserter.focusedText() ?? "")
    }

    /// Rebuilds the recognizer's phrase-boosting tree when the phrase list changed (off the main thread).
    func updateBias(context: [String] = []) async {
        guard let biasEngine else { return }
        let phrases = vocabulary.phrases(context: context)
        let builtin = vocabulary.builtinPhrases
        guard let rejected = await Task.detached(priority: .userInitiated, operation: {
            biasEngine.applyVocabulary(phrases: phrases, builtin: builtin)
        }).value else { return }
        vocabulary.rejected = rejected
        vocabulary.activeCount = phrases.count - rejected.filter(phrases.contains).count
    }

    /// Settings → Звук → «Микрофон»: automatic (the built-in microphone while headphones are connected) or the chosen
    /// one.
    func applyMicPreference() {
        mic.applyPreference()
    }

    /// Settings → Диктовка → Микрофон.
    func applyMicKeepWarm() {
        mic.keepWarm = MicKeepWarm.current.duration
        try? mic.applyKeepWarm()
    }
}
