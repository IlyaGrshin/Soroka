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
    var removeFillers = UserDefaults.standard.bool(forKey: SettingsKey.removeFillers) {
        didSet { UserDefaults.standard.set(removeFillers, forKey: SettingsKey.removeFillers) }
    }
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
    /// Some text of the current dictation went in with ⌘V (the field is not read back).
    private var insertedViaPasteboard = false

    private let mic = MicSource(backend: .configured)
    /// No App Nap / timer coalescing while a dictation runs (key down → text inserted); nothing while idle.
    private let activity = ActivityAssertion(options: ActivityAssertion.dictation, reason: "Dictation")
    /// The previous key press (or launch): a press after `idleGap` also records `dictation.hotkey_after_idle_ms`.
    private var lastPress = Timestamp.now()
    private static let idleGap: Double = 300
    private let hotkey = FnKeyMonitor()
    private let inserter = TextInserter()
    private let hud = PartialHUD()
    /// Glowing caret that morphs into a bubble with the live text; `defaults write com.grshn.soroka caretOverlay -bool NO`
    /// falls back to the plain hint under the caret.
    private let overlay = CaretOverlay()
    private var useOverlay: Bool { UserDefaults.standard.object(forKey: "caretOverlay") as? Bool ?? true }
    private var engine: (any ASREngine)?
    /// The RU dictation engine when it supports phrase boosting (GigaAM e2e_rnnt).
    private var biasEngine: GigaAMRNNTEngine?
    private var lastBiasPhrases: [String] = []
    private var pipeline: DictationPipeline?
    private var hotkeyTask: Task<Void, Never>?
    private var pressTrace: TraceContext?
    /// Inserts finalized segments into the focused field while the key is held.
    private var insertionTask: Task<Timestamp?, Never>?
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
    /// Live insertion pacing per app (measured insertion cost; pasteboard apps get bigger, rarer chunks).
    private var livePacing = LiveInsertionPacing()
    #if DEBUG
    /// Developer tools: text inserted in the current dictation (dataset capture only; never logged).
    private var devInserted = ""
    #endif

    var menuBarSymbol: String {
        switch phase {
        case .listening: "waveform.circle.fill"
        case .processing: "ellipsis.circle"
        case .failed, .needsSetup: "exclamationmark.circle"
        default: "waveform"
        }
    }

    /// Dictation can be used now (possibly on the CPU bridge while the Neural Engine model is still being prepared).
    var dictationWorks: Bool { phase == .ready || phase == .listening || phase == .processing }

    /// Required setup (permissions, a recognizer) is incomplete: dictation cannot start.
    var setupMissing: Bool {
        !micGranted || (dictationKey.needsInputMonitoring && !inputMonitoringGranted) || !accessibilityGranted
            || !hasDictationModel
    }

    /// `autoStart: false` for previews (no permission checks, no models).
    init(autoStart: Bool = true) {
        SettingsKey.registerDefaults()
        removeFillers = UserDefaults.standard.bool(forKey: SettingsKey.removeFillers)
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
                if !replaced, self.pipeline != nil, !self.starting, self.dictationModelUnchanged {
                    self.prepareInBackground()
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

    /// The dictation key changed: listen to the new key, or wait for its permission (Fn: Input Monitoring).
    private func applyDictationKey() {
        refreshPermissions()
        if setupMissing {
            hotkey.stop()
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
            return
        }
        phase = .starting
        do {
            let engine = try makeEngine()
            try await engine.prepare()
            self.engine = engine
            biasEngine = engine as? GigaAMRNNTEngine
            await updateBias()
            modelDescription = engine.descriptor.variantKey
            mic.keepWarm = MicKeepWarm.current.duration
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
        } catch {
            PerfRecorder.shared.recordError(error, area: "engine")
            phase = .failed(error.localizedDescription)
        }
    }

    /// The routed dictation model is the one running (a pack change needs no recognizer reload).
    private var dictationModelUnchanged: Bool {
        guard DictationEngineChoice.effective == .auto, let current = dictationRoute else { return false }
        let route = Routing.route(.dictation, .ru) ?? Routing.route(.dictation, .en)
        return route?.choice.model == current.choice.model
    }

    /// After the recognizer: the models dictation can do without for now, in `PreparationOrder` (end of phrase,
    /// the other language's recognizer, speaker labels), one at a time in the background. Starting captions or a
    /// call then finds them ready instead of waiting for the first Neural Engine compile.
    private func prepareInBackground() {
        let turnDetection = UserDefaults.standard.bool(forKey: SettingsKey.turnDetection)
        let languages = Set(ModelLocator.installedLanguages.compactMap(RouteLanguage.init(rawValue:)))
        let items = PreparationOrder.background(dictation: dictationRoute?.language ?? .ru, languages: languages,
                                                turnDetection: turnDetection)
        let dictationFiles = Set(dictationRoute?.choice.files ?? [])
        var seen = Set<URL>()
        let requests = items.compactMap { item -> ModelPrewarmRequest? in
            guard let route = Routing.route(item.task, item.language), let file = route.choice.files.first,
                  !dictationFiles.contains(file) else { return nil }
            let url = Routing.url(route.choice)
            guard seen.insert(url).inserted else { return nil }
            return ModelPrewarmRequest(url: url, computeUnit: Routing.computeUnit(route.choice))
        }
        _ = ModelRuntime.prewarm(requests)
        attachTurnDetector(enabled: turnDetection)
        removeCPUBridgeLeftovers()
    }

    private var bridgeLeftoversChecked = false

    /// Core ML, once per launch: removes the CPU bridge's programs (0.4–1.2 GB per function in Core ML's cache) that
    /// an earlier run left when it quit before its recognizers reached the Neural Engine. Only functions recorded as
    /// compiled for the Neural Engine are touched; a bridge running now cleans up after itself (`CoreMLRunner`).
    private func removeCPUBridgeLeftovers() {
        guard ModelRuntime.active == .coreML, !bridgeLeftoversChecked else { return }
        bridgeLeftoversChecked = true
        var models = Set<URL>()
        for task in [RouteTask.dictation, .captions, .postCall] {
            for language in [RouteLanguage.ru, .en] {
                guard let route = Routing.route(task, language), Routing.computeUnit(route.choice) == .neuralEngine,
                      !route.choice.files.isEmpty else { continue }
                models.insert(ModelRuntime.asset(for: Routing.url(route.choice)))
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
        lastBiasPhrases = []
        modelDescription = "—"
        await start()
    }

    /// Dictation engine: `dictationEngine` user default ("auto" default: the routing table under the current
    /// conditions | "gigaam-rnnt" | "gigaam" (ctc) | "parakeet").
    private func makeEngine() throws -> any ASREngine {
        let preferred = DictationEngineChoice.effective.rawValue
        dictationRoute = nil
        dictationAsset = nil
        // Russian first; with only the English pack installed, dictation runs in English.
        if preferred == "auto", let route = Routing.route(.dictation, .ru) ?? Routing.route(.dictation, .en) {
            log.info("dictation route: \(route.label, privacy: .public)")
            dictationRoute = route
            if let file = route.choice.files.first {
                dictationAsset = ((file as NSString).lastPathComponent, String(describing: Routing.computeUnit(route.choice)))
            }
            return try Routing.makeASR(route.choice)
        }
        if preferred == "parakeet", let found = ModelLocator.parakeetUltra() {
            return try ParakeetEngine(modelURL: found.url, quantization: found.quantization, encoderUnit: .neuralEngine)
        }
        if preferred == "gigaam-rnnt", let dir = ModelLocator.gigaAMRNNT() {
            // Swift greedy decoder weights (rnnt_step_weights.f16), if linked by Tools/install_dev_models.sh.
            return try GigaAMRNNTEngine(directory: dir, encoderUnit: .neuralEngine,
                                        stepDirectory: ModelLocator.modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused"))
        }
        guard let found = ModelLocator.gigaAM() else {
            throw SorokaError.modelNotFound(String(localized: "распознавание, папка \(ModelLocator.modelsDirectory.path)", comment: "Detail in «Soroka can't find a model (…)»"))
        }
        // Static-shape asset → Neural Engine; dynamic assets run fastest on CPU (ANE re-specializes per length).
        return try GigaAMEngine(modelURL: found.url, quantization: found.quantization,
                                computeUnit: found.quantization == "fp16_ane" ? .neuralEngine : .cpu)
    }

    /// Re-routes dictation when the conditions change (power, heat, memory): parameters apply from the next
    /// dictation, a different model restarts the engine — `restartEngine` waits for the key release.
    private func watchRoute() {
        guard routeWatch == nil else { return }
        let routes = Routing.router.watch(task: .dictation, language: dictationRoute?.language ?? .ru,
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
        let firstTime = !UserDefaults.standard.bool(forKey: "inputMonitoringRequested")
        UserDefaults.standard.set(true, forKey: "inputMonitoringRequested")
        if !FnKeyMonitor.requestPermission(), !firstTime { SystemSettingsPane.inputMonitoring.open() }
        refreshPermissions()
    }

    func requestAccessibility() {
        let firstTime = !UserDefaults.standard.bool(forKey: "accessibilityRequested")
        UserDefaults.standard.set(true, forKey: "accessibilityRequested")
        TextInserter.requestAccessibilityPermission()
        if !firstTime, !TextInserter.hasAccessibilityPermission { SystemSettingsPane.accessibility.open() }
        refreshPermissions()
    }

    private func listenForHotkey() {
        hotkeyTask = Task { [weak self] in
            guard let events = self?.hotkey.events else { return }
            for await event in events {
                await self?.handle(event)
            }
        }
    }

    /// Options for one dictation: settings, the Smart Turn text cue and the dictation route.
    private func dictationOptions() -> DictationOptions {
        var options = DictationOptions()
        options.removeFillers = removeFillers
        options.turnDetection = UserDefaults.standard.bool(forKey: SettingsKey.turnDetection)
        options.turnThreshold = UserDefaults.standard.float(forKey: SettingsKey.turnThreshold)
        // Text cue fused with Smart Turn (off by default, Tools/convert/smart_turn/RESULTS.md «Text cue»):
        // `defaults write com.grshn.soroka turnTextCue -bool YES`; with it, unfinished phrases wait 0.7 s.
        if UserDefaults.standard.bool(forKey: SettingsKey.turnTextCue) {
            options.turnTextCue = true
            options.turnTextThreshold = options.turnThreshold
            options.incompletePause = 0.7
        }
        // Live text every ~0.3 s (default); `defaults write com.grshn.soroka streamingPartials -bool NO` → 1 s partials.
        options.streamingPartials = UserDefaults.standard.object(forKey: "streamingPartials") as? Bool
            ?? dictationRoute?.choice.bool("streamingPartials") ?? true
        if let hop = dictationRoute?.choice.double("partialHop") { options.partialHop = hop }
        return options
    }

    private func handle(_ event: HotkeyEvent) async {
        guard let pipeline else { return }
        switch event {
        case let .pressed(eventTime, callbackTime):
            log.info("dictation key down (phase \(String(describing: self.phase), privacy: .public))")
            guard phase == .ready else { return }
            activity.hold()
            // The hop from the hotkey thread to the main actor: App Nap would show up here, not in the
            // event → callback metric. Recorded separately for the first press after ≥ 5 min without one.
            let handlerTime = Timestamp.now()
            PerfRecorder.shared.record("dictation.hotkey_main_ms", callbackTime.milliseconds(to: handlerTime))
            if lastPress.milliseconds(to: eventTime) > Self.idleGap * 1_000 {
                PerfRecorder.shared.record("dictation.hotkey_after_idle_ms", eventTime.milliseconds(to: handlerTime))
            }
            lastPress = eventTime
            #if DEBUG
            DevTools.shared.dictationBegan(fnDown: eventTime)
            devInserted = ""
            #endif
            var trace = TraceContext()
            trace.mark(.hotkeyDown, at: eventTime)
            trace.mark(.hotkeyCallback, at: callbackTime)
            pressTrace = trace
            insertedViaPasteboard = false
            let options = dictationOptions()
            await pipeline.setOptions(options)
            do {
                let events = try await pipeline.begin(trace: trace)
                let inserter = inserter
                let hud = hud
                let overlay = overlay
                let useOverlay = useOverlay
                if useOverlay { overlay.begin() }
                // Live insertion (Settings → Диктовка → «Вставлять текст во время речи»): stable words go into the
                // field while the key is held; each segment's commit inserts only the rest (same final text).
                let liveEnabled = UserDefaults.standard.bool(forKey: SettingsKey.liveInsertion) && options.streamingPartials
                let replacements = vocabulary.replacements
                let pipelineOptions = options
                insertionTask?.cancel() // never two consumers inserting at once
                insertionTask = Task { @MainActor in
                    var lastInserted: Timestamp?
                    var cursor = LiveInsertionCursor(policy: liveEnabled ? .fine : .off,
                                                     fillers: { pipelineOptions.postProcess($0) },
                                                     replacements: { replacements.apply($0) },
                                                     replacementKeys: replacements.entries.map(\.from),
                                                     fillerPhrases: pipelineOptions.removedFillerPhrases)
                    /// The newest partial (overlay text for a chunk that goes in after the previous segment's commit).
                    var lastPartial: DictationPartial?
                    // Onboarding "try it": Soroka itself is the field.
                    @MainActor func tryIt() -> Bool { self.tryItActive && NSApp.isActive }
                    @MainActor func preceding() -> String? { tryIt() ? String(self.tryItText.suffix(64)) : inserter.precedingText() }
                    /// `method`: 0 Accessibility, 1 pasteboard, 2 in-app.
                    @MainActor func put(_ text: String) async -> (method: Int, at: Timestamp) {
                        if tryIt() {
                            self.tryItText += text
                            return (2, .now())
                        }
                        let start = Timestamp.now()
                        let result = await inserter.insert(text)
                        self.livePacing.record(app: result.bundleID, ms: start.milliseconds(to: result.completedAt))
                        if result.method == .pasteboard { self.insertedViaPasteboard = true }
                        #if DEBUG
                        if DevTools.shared.captureEnabled { self.devInserted += text }
                        #endif
                        return (result.method == .pasteboard ? 1 : 0, result.completedAt)
                    }
                    @MainActor func perform(_ steps: [LiveInsertionStep], segment: Int) async -> (method: Int, at: Timestamp)? {
                        var last: (method: Int, at: Timestamp)?
                        for step in steps {
                            switch step {
                            case .insert(let text):
                                last = await put(text)
                            case let .correct(inserted, final, fallback):
                                var fixed = false
                                if tryIt() {
                                    if self.tryItText.hasSuffix(inserted) {
                                        self.tryItText = String(self.tryItText.dropLast(inserted.count)) + final
                                        fixed = true
                                    }
                                } else {
                                    fixed = inserter.replaceBeforeCaret(inserted, with: final)
                                }
                                #if DEBUG
                                if fixed, DevTools.shared.captureEnabled, self.devInserted.hasSuffix(inserted) {
                                    self.devInserted = String(self.devInserted.dropLast(inserted.count)) + final
                                }
                                DevTools.shared.liveDivergence(segment, corrected: fixed)
                                #endif
                                PerfRecorder.shared.record("dictation.live_divergence_corrected", fixed ? 1 : 0)
                                if fixed { last = (0, .now()) } else if !fallback.isEmpty { last = await put(fallback) }
                            }
                        }
                        return last
                    }
                    /// A live chunk: its words pour from the overlay into the caret as they go into the field.
                    @MainActor func insertChunk(_ text: String, before: Int, show: Bool = true) async {
                        let segment = cursor.segment, after = cursor.insertedWords
                        if show, let partial = lastPartial, partial.segment == segment {
                            if useOverlay {
                                overlay.update(stable: partial.stable, volatile: partial.volatile, skipping: before, pouring: after - before)
                            } else {
                                hud.show(partial.text.split(whereSeparator: \.isWhitespace).dropFirst(after).joined(separator: " "))
                            }
                        }
                        #if DEBUG
                        DevTools.shared.chunkStarted(segment)
                        #endif
                        let (method, at) = await put(text)
                        #if DEBUG
                        DevTools.shared.chunkEnded(segment, words: after, method: method, at: at)
                        #endif
                        lastInserted = at
                    }
                    for await event in events {
                        switch event {
                        case .partial(let partial):
                            if !partial.isEmpty { lastPartial = partial }
                            #if DEBUG
                            DevTools.shared.shown(event)
                            #endif
                            if liveEnabled {
                                cursor.policy = tryIt() ? .fine : self.livePacing.policy(
                                    app: NSWorkspace.shared.frontmostApplication?.bundleIdentifier,
                                    pasteboard: inserter.frontmostUsesPasteboard())
                            }
                            let before = partial.segment == cursor.segment ? cursor.insertedWords : 0
                            if !partial.isEmpty,
                               let chunk = cursor.partial(segment: partial.segment, words: partial.words, agreed: partial.agreed,
                                                          evidence: partial.evidence, now: Timestamp.now().seconds, preceding: preceding) {
                                await insertChunk(chunk, before: before)
                            } else if useOverlay {
                                overlay.update(stable: partial.stable, volatile: partial.volatile, skipping: before)
                            } else {
                                hud.show(partial.text.split(whereSeparator: \.isWhitespace).dropFirst(before).joined(separator: " "))
                            }
                        case .segment(let segment):
                            if !useOverlay { hud.hide() }
                            #if DEBUG
                            DevTools.shared.shown(event)
                            DevTools.shared.insertionStarted(segment.index)
                            #endif
                            // Context left of the cursor already includes earlier segments (spacing, capitalization).
                            let before = segment.index == cursor.segment ? cursor.insertedWords : 0
                            let steps = cursor.final(segment: segment.index, text: segment.text, preceding: preceding)
                            if useOverlay, !tryIt() {
                                var shown = "", first = before
                                for step in steps {
                                    switch step {
                                    case .insert(let text): shown += text
                                    case .correct(_, let final, _):
                                        shown = final
                                        first = 0
                                    }
                                }
                                overlay.update(text: shown, final: true, firstIndex: first)
                            }
                            let result = await perform(steps, segment: segment.index)
                            let landed = result?.at ?? .now()
                            #if DEBUG
                            DevTools.shared.insertionEnded(segment.index, method: result?.method ?? 3, at: landed)
                            #endif
                            if result != nil {
                                PerfRecorder.shared.record("dictation.segment_insert_ms", segment.cutAt.milliseconds(to: landed))
                                lastInserted = landed
                            }
                            // A partial of the next segment that arrived before this commit.
                            if let chunk = cursor.resume(now: Timestamp.now().seconds, preceding: preceding) {
                                await insertChunk(chunk, before: 0, show: false) // the previous text is still pouring
                            }
                        }
                    }
                    // Cancelled: the dictation failed. Nothing more goes into the field (not even into the next dictation's).
                    if Task.isCancelled {
                        hud.hide()
                        return lastInserted
                    }
                    if let landed = await perform(cursor.finish(), segment: cursor.segment) { lastInserted = landed.at }
                    if liveEnabled {
                        PerfRecorder.shared.record("dictation.live_chunks", Double(cursor.chunks))
                        PerfRecorder.shared.record("dictation.live_divergences", Double(cursor.divergences))
                    }
                    hud.hide()
                    return lastInserted
                }
                phase = .listening
                corrections.began(inserter, enabled: vocabulary.learnsFromCorrections)
                #if DEBUG
                DevTools.shared.snapshotField(inserter)
                #endif
                // Names/terms from the field being edited (the first segment is ≥ 1.5 s away). Not awaited: the key
                // release must not queue behind it, and the Accessibility read + extraction run off the main thread.
                let useFieldText = vocabulary.useFieldText
                Task { [weak self] in
                    let context = useFieldText ? await Self.fieldTerms(inserter) : []
                    await self?.updateBias(context: context)
                }
            } catch {
                overlay.cancel()
                #if DEBUG
                DevTools.shared.dictationCancelled()
                #endif
                PerfRecorder.shared.recordError(error, area: "dictation")
                phase = .failed(error.localizedDescription)
            }
        case let .released(eventTime, _):
            guard phase == .listening else { return }
            phase = .processing
            var release = TraceContext()
            release.mark(.hotkeyUp, at: eventTime)
            #if DEBUG
            DevTools.shared.fnReleased(at: eventTime)
            #endif
            do {
                let result = try await pipeline.end(trace: release)
                var trace = result.trace
                // Segments were inserted as they were recognized; wait for the last one to land
                // (the overlay collapses into the caret meanwhile).
                var last: Timestamp?
                let pending = insertionTask
                if useOverlay { await overlay.finish { last = await pending?.value } } else { last = await pending?.value }
                if let last { trace.mark(.inserted, at: Swift.max(last, trace.time(of: .postProcessed) ?? last)) } else { trace.mark(.inserted) }
                insertionTask = nil
                if last != nil { corrections.inserted(viaPasteboard: insertedViaPasteboard) } else { corrections.discard() }
                PerfRecorder.shared.record(trace)
                PerfRecorder.shared.record("dictation.audio_s", result.audioDuration) // telemetry: count + bucketed total
                lastText = vocabulary.replacements.apply(result.text)
                lastLatencyMs = trace.milliseconds(.endToEnd)
                metrics = PerfRecorder.shared.snapshot()
                #if DEBUG
                PerfSnapshotSharing.persist()
                DevTools.shared.dictationFinished(pipeline: pipeline, engine: engine, result: result, insertedText: devInserted,
                                                  labels: devLabels())
                #endif
            } catch {
                // The segment stream is finished; stop the insertion task so it inserts nothing more.
                insertionTask?.cancel()
                insertionTask = nil
                overlay.cancel()
                corrections.discard()
                #if DEBUG
                DevTools.shared.dictationCancelled()
                #endif
                PerfRecorder.shared.recordError(error, area: "dictation")
                lastText = String(localized: "Ошибка: \(error.localizedDescription)", comment: "Dictation status")
            }
            phase = .ready
            if restartPending { await restartEngine() }
        case .cancelled:
            guard phase == .listening else { return }
            // Dictation key + another key (chord): stop capturing. Segments already inserted stay (the app's undo removes them).
            do {
                _ = try await pipeline.end(trace: TraceContext())
                _ = await insertionTask?.value
            } catch {
                insertionTask?.cancel()
            }
            overlay.cancel()
            corrections.discard()
            #if DEBUG
            DevTools.shared.dictationCancelled()
            #endif
            insertionTask = nil
            phase = .ready
            if restartPending { await restartEngine() }
        }
    }

    #if DEBUG
    /// Journal labels of a dictation (settings that change latency; no text).
    private func devLabels() -> [String: String] {
        let defaults = UserDefaults.standard
        return [
            "engine": modelDescription,
            "lang": "ru",
            "streaming_partials": String(defaults.object(forKey: "streamingPartials") as? Bool ?? true),
            "turn_detection": String(defaults.bool(forKey: SettingsKey.turnDetection)),
            "mic_keep_warm": MicKeepWarm.current.rawValue,
            "overlay": String(useOverlay),
            "remove_fillers": String(removeFillers),
            "live_insertion": String(defaults.bool(forKey: SettingsKey.liveInsertion)),
            "app": NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "",
        ]
    }
    #endif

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
        guard phrases + builtin != lastBiasPhrases else { return }
        lastBiasPhrases = phrases + builtin
        let rejected = await Task.detached(priority: .userInitiated) {
            biasEngine.setBiasPhrases([(phrases, GigaAMRNNTEngine.defaultBiasWeight), (builtin, GigaAMRNNTEngine.builtinBiasWeight)])
        }.value
        vocabulary.rejected = rejected
        vocabulary.activeCount = phrases.count - rejected.filter(phrases.contains).count
    }

    /// Settings → Диктовка → Микрофон.
    func applyMicKeepWarm() {
        mic.keepWarm = MicKeepWarm.current.duration
        try? mic.applyKeepWarm()
    }
}
