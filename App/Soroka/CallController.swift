import os
import AppKit
import Observation
import SorokaAudio
import SorokaCalls
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaRouter

/// Records a call: mic = "Я", call app audio = "Собеседники" (process tap). Live: per-role transcription (language per
/// channel) + captions (`captionsLanguage`, auto by default); after stop: Nemotron diarization of the app channel →
/// per-speaker language → per-turn recognition (GigaAM for RU, Parakeet Unified for EN) →
/// stored text-only transcript.
private let callLog = Logger(subsystem: "com.grshn.soroka", category: "calls")

@MainActor @Observable
final class CallController {
    enum Phase: Equatable {
        case idle
        case recording(app: String)
        /// Live captions of an app's audio only: no microphone, nothing recorded or stored.
        case captioning(app: String)
        case processing
        case failed(String)

        /// Recording, captioning or processing: captures and engines are in use, nothing else may start.
        var isActive: Bool {
            switch self {
            case .recording, .captioning, .processing: true
            case .idle, .failed: false
            }
        }
    }

    var phase: Phase = .idle {
        didSet {
            guard phase != oldValue else { return }
            if phase.isActive { activity.hold() } else { activity.release() }
            // A call that began during the previous call's post-call pass starts now.
            if phase == .idle { autoStartIfNeeded() }
        }
    }
    /// No App Nap and no idle system sleep while a call is recorded, captioned or processed; nothing while idle.
    private let activity = ActivityAssertion(options: ActivityAssertion.call, reason: "Call recording or live captions")
    /// Post-call processing progress while `phase == .processing`.
    private(set) var postCall: PostCallStatus?
    /// A recording or captions are starting (recognizers / speaker models loading); nil otherwise.
    private(set) var startingSince: Date?
    /// A call app currently using the microphone (offered in the menu when not recording).
    var detected: CallDetector.ActiveCall?
    /// Persisted in `SettingsKey.captionsEnabled` (default on): read at launch, written on every change (the menu's
    /// switch binds to it directly).
    var captionsEnabled = UserDefaults.standard.object(forKey: SettingsKey.captionsEnabled) as? Bool ?? SettingsKey.Default.captionsEnabled {
        didSet { UserDefaults.standard.set(captionsEnabled, forKey: SettingsKey.captionsEnabled) }
    }
    var autoStart = UserDefaults.standard.bool(forKey: SettingsKey.autoStartCallRecording) {
        didSet {
            UserDefaults.standard.set(autoStart, forKey: SettingsKey.autoStartCallRecording)
            autoStartIfNeeded() // turned on during a call: record it now
        }
    }
    /// Live captions language, "auto" (default: detected from the first speech and per speaker) | "ru" | "en";
    /// stored in `SettingsKey.captionsLanguage` (also written by Settings via `@AppStorage`, so it is read from the
    /// defaults each time).
    var captionsLanguage: String {
        get {
            access(keyPath: \.captionsLanguage)
            return UserDefaults.standard.string(forKey: SettingsKey.captionsLanguage) ?? SettingsKey.Default.captionsLanguage
        }
        set {
            withMutation(keyPath: \.captionsLanguage) {
                UserDefaults.standard.set(newValue, forKey: SettingsKey.captionsLanguage)
            }
        }
    }
    /// Calls list, newest first: placeholders built from `CallMetadata` (no segments, `isPlaceholder`), plus full
    /// transcripts the browser saved back after an edit. Load the full transcript with `loadTranscript(_:)`.
    private(set) var transcripts: [CallTranscript] = []
    /// True while the list is being (re)loaded off the main thread.
    private(set) var isLoadingList = false
    private var listGeneration = 0

    /// The running capture has delivered only silence for `SystemAudioAccess.silenceLimit`: system audio access
    /// was probably denied (the menu offers System Settings). Cleared as soon as sound arrives.
    private(set) var systemAudioSilent = false
    private var silenceWatch: Task<Void, Never>?
    /// The first-use explanation is on screen (auto-start polling must not ask twice).
    private var askingSystemAudio = false
    /// Auto-start was declined at the explanation for this call app process: don't ask again for it.
    private var declinedPID: pid_t?
    /// The call being recorded, and a call the user stopped while it was still going: not auto-started again until
    /// its app releases the microphone.
    private var recordingPID: pid_t?
    private var stoppedPID: pid_t?
    /// An auto-start is on its way (`start` has not set `startingSince` yet): a second event must not start another.
    private var autoStartPending = false

    /// Stored transcripts and their search index.
    let archive = CallArchive()
    private(set) var searchResults: [CallIndex.Hit] = []
    private let captions = CaptionsPanel()
    private var mic: MicSource?
    private var tap: ProcessTapCapture?
    private var tasks: [Task<[TranscriptSegment], Error>] = []
    private var captionTask: Task<Void, Never>?
    private var diarizationTask: Task<Void, Never>?
    private var spoolTask: Task<Void, Never>?
    private var spool: TemporaryAudioSpool?
    private(set) var startedAt = Date()
    private var appName = ""
    /// Core Audio reports when a call app takes or releases the microphone (no polling while idle).
    private let monitor = CallMonitor()
    /// Auto-stop grace: the call app has not used the microphone since this task started.
    private var missingTask: Task<Void, Never>?
    /// Engines kept loaded between calls and captions; dropped when packs change (`releaseEngines`).
    private struct Engines {
        /// Per-language recognizers of calls (RU: GigaAM e2e_rnnt, EN: Parakeet Unified).
        var recognizers: CallRecognizers?
        /// RU engine (captions + calls).
        var russian: GigaAMRNNTEngine?
        /// The phrase groups last set on `russian` (`setBiasPhrases` is skipped while the vocabulary is unchanged).
        var russianBias: [[String]] = []
        /// EN engine (captions + calls).
        var english: ParakeetEngine?
        var nemotron: NemotronDiarizer?
        /// Asset file of the loaded `nemotron` (the route can switch it, e.g. under memory pressure).
        var nemotronFile: String?
    }
    private var engines = Engines()
    /// Dictation's vocabulary (`AppModel.vocabulary`): calls and captions boost the same terms.
    private let vocabulary: Vocabulary
    /// The running captions (auto mode receives speaker labels).
    private var liveCaptions: LiveCaptions?
    #if DEBUG
    /// Developer tools session of the running captions / call (nil when the tools are off).
    private var dev: DevCallCapture?
    #endif

    init(vocabulary: Vocabulary = Vocabulary()) {
        self.vocabulary = vocabulary
        guard Features.calls else { return } // no archive read, no call detection
        reload()
        // Packs changed: drop cached engines so the next call / captions load what is installed now.
        NotificationCenter.default.addObserver(forName: .modelPacksChanged, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.releaseEngines() }
        }
        // Reports arrive on the monitor's queue in order; the main queue keeps that order.
        monitor.start { [weak self] call in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.detectedChanged(call) } }
        }
        // The captions panel's close button: ends captions-only mode; during a recording it only hides the panel.
        captions.onClose = { [weak self] in
            guard let self else { return }
            if case .captioning = phase { Task { await self.stopCaptions() } } else { captions.hide() }
        }
    }

    /// Reloads the calls list in the background (metadata only; see `refreshList()`).
    func reload() {
        Task { await refreshList() }
    }

    /// Reads the calls list from the index off the main thread (the first run after an update migrates old files
    /// into it once) and publishes it; a newer refresh supersedes an older one still running.
    func refreshList() async {
        listGeneration += 1
        let generation = listGeneration
        isLoadingList = true
        let archive = archive
        let list = await Task.detached(priority: .userInitiated) { archive.list() }.value
        guard generation == listGeneration else { return }
        transcripts = list
        isLoadingList = false
    }

    /// The call app using the microphone changed (`CallMonitor`): auto-start / auto-stop.
    private func detectedChanged(_ call: CallDetector.ActiveCall?) {
        detected = call
        if call?.pid != stoppedPID { stoppedPID = nil }
        autoStartIfNeeded()
        // Auto-stop only in auto mode and only after the app has not used the mic for 15 s
        // (muting in the call app can briefly release the input).
        guard autoStart, case .recording = phase, call == nil else {
            missingTask?.cancel()
            missingTask = nil
            return
        }
        guard missingTask == nil else { return }
        missingTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(15))
            guard !Task.isCancelled, let self else { return }
            missingTask = nil
            guard autoStart, case .recording = phase, detected == nil else { return }
            callLog.info("auto-stop: the call app released the microphone 15 s ago")
            await stop()
        }
    }

    private func autoStartIfNeeded() {
        guard Features.calls, autoStart, phase == .idle, startingSince == nil, !autoStartPending, !askingSystemAudio,
              let call = detected, call.pid != declinedPID, call.pid != stoppedPID else { return }
        autoStartPending = true
        Task {
            await start(call)
            autoStartPending = false
        }
    }

    /// Forgets loaded recognizers and speaker models when idle (a running call keeps its own).
    private func releaseEngines() {
        guard !phase.isActive else { return }
        engines = Engines()
    }

    /// Apple's SpeechTranscriber for English (system model, downloaded by macOS on first use): captions and calls
    /// when the English pack is not installed. nil when the system does not offer English, always on macOS 15
    /// (no SpeechTranscriber there, `SpeechTranscriberEngine.isSupported` is false).
    private func appleEnglish() async -> SpeechTranscriberEngine? {
        let engine = SpeechTranscriberEngine(language: .en)
        guard await engine.isSupported() else { return nil }
        do {
            try await engine.prepare()
            return engine
        } catch {
            callLog.error("Apple SpeechTranscriber unavailable: \(String(describing: error), privacy: .public)")
            return nil
        }
    }

    /// GigaAM e2e_rnnt (Russian: captions and calls, routed `captions/ru`), loaded once; nil if not installed.
    private func russianEngine() async throws -> GigaAMRNNTEngine? {
        if engines.russian == nil, let route = Routing.route(.captions, .ru), route.choice.engine == "gigaam_v3_e2e_rnnt" {
            let engine = try Routing.makeRNNT(route.choice)
            try await engine.prepare()
            engines.russian = engine
            engines.russianBias = []
        }
        guard let engine = engines.russian else { return nil }
        // Same vocabulary as dictation (own terms + replacement sources, the built-in list at its lighter weight).
        let phrases = vocabulary.phrases(), builtin = vocabulary.builtinPhrases
        if [phrases, builtin] != engines.russianBias {
            engines.russianBias = [phrases, builtin]
            let groups: [(phrases: [String], weight: Float)] = [(phrases, GigaAMRNNTEngine.defaultBiasWeight),
                                                                (builtin, GigaAMRNNTEngine.builtinBiasWeight)]
            _ = await Task.detached(priority: .userInitiated) { engine.setBiasPhrases(groups) }.value
        }
        return engine
    }

    /// Parakeet Unified (English: captions and calls, routed `captions/en`), loaded once; nil if not installed.
    private func englishRecognizer() async throws -> ParakeetEngine? {
        if engines.english == nil, let route = Routing.route(.captions, .en), route.choice.engine == "parakeet_unified_en" {
            let engine = try Routing.makeParakeet(route.choice)
            try await engine.prepare()
            engines.english = engine
        }
        return engines.english
    }

    /// Calls: GigaAM e2e_rnnt for Russian, Parakeet Unified for English, the language decided per channel / speaker
    /// (`LanguageIdentifier`, only between installed languages); one of them is enough. With neither pack installed,
    /// Apple's SpeechTranscriber transcribes in English.
    private func makeRecognizers() async throws -> CallRecognizers {
        let ru = try await russianEngine(), en = try await englishRecognizer()
        if ru == nil, en == nil, let apple = await appleEnglish() { return CallRecognizers(ru: nil, en: nil, fallback: apple) }
        guard ru != nil || en != nil else { throw SorokaError.modelNotFound(String(localized: "модель распознавания", comment: "Detail in «Soroka can't find a model (…)»")) }
        return CallRecognizers(ru: ru, en: en)
    }

    /// Live captions by the `captionsLanguage` user default: "auto" (default) — language ID on the first speech and
    /// per new speaker, then GigaAM or Parakeet streaming (`LiveCaptions.AutoLanguage`); "ru" — GigaAM e2e_rnnt
    /// buffered streaming; "en" — Parakeet Unified. Models, the RU hop and the EN latency come from the routing table
    /// (`captionsHop` user default overrides the hop). Falls back to the installed one if a model is missing; English
    /// without the Parakeet pack ("en", or nothing installed) uses Apple's SpeechTranscriber; "auto" only switches
    /// between installed languages. "en" with neither the pack nor the system recognizer (macOS 15) asks for the
    /// English pack instead of captioning English speech with the Russian model.
    private func makeCaptions() async throws -> LiveCaptions? {
        let language = captionsLanguage
        let enRoute = Routing.route(.captions, .en)
        let hop = captionsHop
        let latency = enRoute?.choice.string("latency").flatMap(ParakeetEngine.StreamingLatency.init(rawValue:)) ?? .ms560
        if language == "en", enRoute == nil {
            if let apple = await appleEnglish() { return LiveCaptions(apple: apple) }
            throw SorokaError.modelNotFound(String(localized: "английский язык", comment: "Detail in «Soroka can't find a model (…)»"))
        }
        let ru = language == "en" && enRoute != nil ? nil : try await russianEngine()
        let en = language == "ru" && ru != nil ? nil : try await englishRecognizer()
        if ru == nil, en == nil, let apple = await appleEnglish() { return LiveCaptions(apple: apple) }
        if let ru, let en {
            var auto = LiveCaptions.AutoLanguage(ru: ru, en: en, streamVAD: try await Routing.makeVAD(),
                                                 speechVAD: try await Routing.makeVAD())
            auto.hop = hop
            auto.latency = latency
            return LiveCaptions(auto: auto)
        }
        if let ru { return LiveCaptions(engine: ru, hop: hop, vad: try await Routing.makeVAD()) }
        if let en { return LiveCaptions(engine: en, latency: latency) }
        return nil
    }

    /// RU captions hop: the `captions/ru` route under the current conditions (`captionsHop` user default overrides).
    private var captionsHop: Double {
        UserDefaults.standard.object(forKey: SettingsKey.captionsHop) != nil
            ? UserDefaults.standard.double(forKey: SettingsKey.captionsHop) : Routing.route(.captions, .ru)?.choice.double("hop") ?? 0.32
    }

    /// Live speaker labels: the `speakers.live` route — Nemotron 3 Diarization (streaming, 0.64 s labels, ~20 ms per 0.48 s step on
    /// the ANE; best on Russian conversations). nil when not installed (captions then have no speaker labels).
    private func makeSpeakerLabeller() async -> (any LiveSpeakerLabeller)? {
        guard let route = Routing.route(.speakersLive), route.choice.engine == "nemotron_diar" else { return nil }
        do {
            let file = route.choice.string("file") ?? ModelLocator.nemotronStepFiles[0]
            if engines.nemotron == nil || engines.nemotronFile != file {
                engines.nemotron = try await NemotronDiarizer(directory: Routing.directory(route.choice), file: file,
                                                              computeUnit: Routing.computeUnit(route.choice))
                engines.nemotronFile = file
            }
            guard let nemotron = engines.nemotron else { return nil }
            callLog.info("live speakers: Nemotron (\(nemotron.config.latencySeconds, format: .fixed(precision: 2)) s latency)")
            return try NemotronLabeller(diarizer: nemotron)
        } catch {
            callLog.error("live speaker labels unavailable: \(String(describing: error), privacy: .public)")
            return nil
        }
    }

    /// Feeds `chunks` to the labeller off the main actor; confirmed labels go to the captions panel and to the
    /// captions themselves (auto language: re-checked per speaker).
    private func labelSpeakers(_ labeller: any LiveSpeakerLabeller, _ chunks: AsyncStream<AudioChunk>) -> Task<Void, Never> {
        let panel = captions
        let live = liveCaptions
        let probe = devProbe
        return Task.detached(priority: .userInitiated) {
            await LiveSpeakerLabelling.run(labeller, chunks, probe: probe) { labels in
                await live?.addSpeakerLabels(labels)
                await MainActor.run { panel.addSpeakerLabels(labels) }
            }
        }
    }

    // MARK: Developer tools (Debug only)

    /// Metrics sink of the dev session (nil in Release or with the tools off).
    private var devProbe: LiveProbe? {
        #if DEBUG
        dev?.probe
        #else
        nil
        #endif
    }

    /// Starts the dev session: metrics → journal; with capture on also audio and committed captions with speakers.
    private func startDevSession(kind: String) {
        #if DEBUG
        let dev = DevCapture.captionsSession(kind: kind, language: captionsLanguage)
        self.dev = dev
        dev?.label("captions_ru_hop", String(captionsHop))
        if let route = Routing.route(.speakersLive) { dev?.label("speakers_live", route.choice.model) }
        captions.onCommitted = dev.map { dev in
            { piece in
                dev.caption(piece.text.trimmingCharacters(in: .whitespaces), speaker: piece.speaker.map { "S\($0 + 1)" },
                            start: piece.start ?? -1, end: piece.end ?? -1)
            }
        }
        #endif
    }

    /// `chunks`, also written to the dev session as `<source>.wav` (capture on).
    private func devRecording(_ chunks: AsyncStream<AudioChunk>, source: String) -> AsyncStream<AudioChunk> {
        #if DEBUG
        dev?.recording(chunks, source: source) ?? chunks
        #else
        chunks
        #endif
    }

    private func finishDevSession() {
        #if DEBUG
        captions.onCommitted = nil
        dev?.finish()
        dev = nil
        #endif
    }

    /// Just-in-time system audio access: the first captions or recording explain why and let macOS ask.
    private func allowSystemAudio(_ purpose: SystemAudioAccess.Purpose, pid: pid_t) async -> Bool {
        guard !SystemAudioAccess.wasRequested else { return true }
        guard !askingSystemAudio else { return false }
        askingSystemAudio = true
        defer { askingSystemAudio = false }
        let allowed = await SystemAudioAccess.ensureRequested(for: purpose)
        if !allowed { declinedPID = pid }
        return allowed
    }

    /// Watches the app channel for sound: none for 20 s → `systemAudioSilent` (probably no access).
    private func watchSilence(_ chunks: AsyncStream<AudioChunk>) {
        silenceWatch?.cancel()
        systemAudioSilent = false
        silenceWatch = SystemAudioAccess.watch(chunks) { [weak self] silent in
            callLog.info("system audio: \(silent ? "silent" : "sound", privacy: .public)")
            self?.systemAudioSilent = silent
        }
    }

    private func endSilenceWatch() {
        silenceWatch?.cancel()
        silenceWatch = nil
        systemAudioSilent = false
    }

    func start(_ call: CallDetector.ActiveCall) async {
        guard !phase.isActive, await allowSystemAudio(.recording, pid: call.pid), !phase.isActive else { return }
        startingSince = .now
        defer { startingSince = nil }
        // Captures started so far: a failure later in the setup must stop them (microphone / system audio indicator).
        var startedMic: MicSource?
        var startedTap: ProcessTapCapture?
        var startedSpool: TemporaryAudioSpool?
        do {
            let recognizers: CallRecognizers
            if let loaded = engines.recognizers { recognizers = loaded } else { recognizers = try await makeRecognizers() }
            engines.recognizers = recognizers
            appName = call.displayName
            startedAt = Date()
            let mic = MicSource(preRollSeconds: 0)
            mic.preferBuiltIn = UserDefaults.standard.bool(forKey: SettingsKey.micPreferBuiltIn) // «Я», as in dictation
            let tap = Self.makeTap(for: call)
            if captionsEnabled { captions.showPreparing() }
            startDevSession(kind: "call")
            startedMic = mic
            let micStream = devRecording(try await mic.startCapture(), source: "mic")
            startedTap = tap
            let tapStreams = AudioTee.split(devRecording(try await tap.startCapture(), source: "remote"), into: 5)
            watchSilence(tapStreams[4])
            let spool = try TemporaryAudioSpool()
            startedSpool = spool
            // Each channel decides its language from its own speech (the mic "Я" separately from the app).
            let me = CallTranscriber(speaker: .me, engine: LanguageRoutedEngine(recognizers), vad: try await Routing.makeVAD(),
                                     language: nil)
            let others = CallTranscriber(speaker: .others, engine: LanguageRoutedEngine(recognizers),
                                         vad: try await Routing.makeVAD(), language: nil)
            tasks = [Task { try await me.run(micStream) }, Task { try await others.run(tapStreams[0]) }]
            spoolTask = Task { await spool.consume(tapStreams[1]) }
            if captionsEnabled, let live = try await makeCaptions() {
                liveCaptions = live
                await live.setProbe(devProbe)
                let panel = captions
                panel.markReady()
                captionTask = Task {
                    try? await live.run(tapStreams[2]) { update in
                        await MainActor.run { panel.update(update) }
                    }
                }
            } else {
                if captionsEnabled { captions.hide() } // no captions model: don't leave «Готовлю модели…» up
                Task { for await _ in tapStreams[2] {} } // drain
            }
            // Live speaker labels for captions; the post-call pass re-labels precisely.
            if captionsEnabled, let labeller = await makeSpeakerLabeller() {
                diarizationTask = labelSpeakers(labeller, tapStreams[3])
            } else {
                Task { for await _ in tapStreams[3] {} }
            }
            self.mic = mic
            self.tap = tap
            self.spool = spool
            recordingPID = call.pid
            phase = .recording(app: appName)
        } catch {
            // Ending the streams also ends the channel transcribers, the spool writer and the captions tasks.
            await startedMic?.stopCapture()
            await startedTap?.stopCapture()
            startedMic?.shutdown()
            startedSpool?.delete()
            tasks = []
            liveCaptions = nil
            endSilenceWatch()
            finishDevSession()
            PerfRecorder.shared.recordError(error, area: "calls")
            phase = .failed(error.localizedDescription)
        }
    }

    /// Live captions for whatever `app` plays (a video, a stream): only the app's audio is tapped, the microphone
    /// stays off, and no audio or text is kept after `stopCaptions()`.
    func startCaptions(_ app: CallDetector.ActiveCall) async {
        guard !phase.isActive, await allowSystemAudio(.captions, pid: app.pid), !phase.isActive else { return }
        startingSince = .now
        defer { startingSince = nil }
        captions.showPreparing()
        do {
            guard let live = try await makeCaptions() else { throw SorokaError.modelNotFound(String(localized: "модель субтитров", comment: "Detail in «Soroka can't find a model (…)»")) }
            liveCaptions = live
            startDevSession(kind: "captions")
            await live.setProbe(devProbe)
            let name = app.displayName
            let tap = Self.makeTap(for: app)
            callLog.info("captions: tapping \(app.bundleID, privacy: .public) → \(tap.bundleIDs.joined(separator: ","), privacy: .public) pids \(tap.processIDs, privacy: .public)")
            let streams = AudioTee.split(devRecording(try await tap.startCapture(), source: "remote"), into: 3)
            #if DEBUG
            // Diagnostic: does the tap deliver at all (a bundle-ID tap on Safari delivered no IO callbacks)?
            Task {
                try? await Task.sleep(for: .seconds(2))
                callLog.info("captions: IO callbacks after 2 s: \(tap.ioCallbacks.count)")
            }
            #endif
            // Silence here means the tap gets no audio (e.g. system audio access denied).
            watchSilence(streams[2])
            let panel = captions
            captionTask = Task {
                try? await live.run(streams[0]) { update in
                    await MainActor.run { panel.update(update) }
                }
            }
            if let labeller = await makeSpeakerLabeller() {
                diarizationTask = labelSpeakers(labeller, streams[1])
            } else {
                Task { for await _ in streams[1] {} }
            }
            panel.markReady()
            self.tap = tap
            phase = .captioning(app: name)
        } catch {
            endSilenceWatch()
            captions.hide()
            finishDevSession()
            PerfRecorder.shared.recordError(error, area: "captions")
            phase = .failed(error.localizedDescription)
        }
    }

    func stopCaptions() async {
        guard case .captioning = phase else { return }
        endSilenceWatch()
        await tap?.stopCapture()
        await captionTask?.value
        await diarizationTask?.value
        captions.flush()
        captions.hide()
        finishDevSession()
        tap = nil
        captionTask = nil
        diarizationTask = nil
        liveCaptions = nil
        phase = .idle
    }

    func stop() async {
        if case .captioning = phase { return await stopCaptions() }
        guard case .recording = phase else { return }
        missingTask?.cancel()
        missingTask = nil
        // Stopped while the call app still uses the microphone (the «Стоп» button): don't auto-start it again.
        if let pid = recordingPID, detected?.pid == pid { stoppedPID = pid }
        recordingPID = nil
        let stoppedAt = Date()
        let callSeconds = stoppedAt.timeIntervalSince(startedAt)
        postCall = PostCallStatus(stage: .finishing, audioSeconds: callSeconds, startedAt: stoppedAt,
                                  expectedTotal: PostCallSpeed.expected(audioSeconds: callSeconds))
        phase = .processing
        endSilenceWatch()
        defer { postCall = nil }
        await mic?.stopCapture()
        await tap?.stopCapture()
        do {
            var segments: [TranscriptSegment] = []
            for task in tasks { segments += try await task.value }
            await spoolTask?.value
            await captionTask?.value
            await diarizationTask?.value
            captions.hide()
            let duration = Date().timeIntervalSince(startedAt)
            PerfRecorder.shared.record("calls.duration_s", duration) // telemetry: count + bucketed total
            var transcript = CallTranscript(startedAt: startedAt, duration: duration, app: appName, language: nil,
                                            engine: engines.recognizers?.variantKey ?? "unknown", segments: segments)
            // Final pass: speaker turns of the app channel (Nemotron offline), each speaker's language,
            // per-turn recognition (falls back to the live "Собеседники" segments).
            captions.flush()
            let audio = try await Self.spooledAudio(spool)
            let postStarted = Timestamp.now()
            let probe = devProbe
            let audioSeconds = Double(audio.count) / 16_000
            let passStarted = Date()
            postCall = PostCallStatus(stage: .diarizing, audioSeconds: audioSeconds, startedAt: passStarted, fraction: 0,
                                      expectedTotal: PostCallSpeed.expected(audioSeconds: audioSeconds))
            if let recognizers = engines.recognizers, !audio.isEmpty, let turns = try await finalPassTurns(audio) {
                probe?.metric("post.diarize_ms", postStarted.milliseconds(to: .now()))
                var stats = CallFinalPass.Stats()
                let box = PostCallProgressBox()
                let sampler = samplePostCall(box)
                let remote: [TranscriptSegment]
                do {
                    remote = try await CallFinalPass.transcribeByTurns(audio, turns: turns, recognizers: recognizers,
                                                                       stats: &stats) { box.set($0) }
                    sampler.cancel()
                } catch {
                    sampler.cancel()
                    throw error
                }
                PostCallSpeed.record(audioSeconds: audioSeconds, seconds: Date().timeIntervalSince(passStarted))
                if let probe {
                    probe.metric("post.lid_ms", stats.lidMs)
                    for (language, ms) in stats.asrMs { probe.metric("post.asr_ms[\(language)]", ms) }
                    for (language, n) in stats.turns { probe.metric("post.turns[\(language)]", Double(n)) }
                    probe.metric("post.audio_s", Double(audio.count) / 16_000)
                    probe.metric("post.total_ms", postStarted.milliseconds(to: .now()))
                }
                if !remote.isEmpty {
                    transcript = CallTranscript(id: transcript.id, startedAt: startedAt, duration: duration, app: appName,
                                                language: nil, engine: transcript.engine,
                                                segments: segments.filter { $0.speaker == .me } + remote)
                }
            }
            spool?.delete()
            finishDevSession()
            postCall?.stage = .saving
            postCall?.fraction = 1
            try await Self.persist(transcript, archive: archive)
            transcripts.insert(CallMetadata(transcript).placeholder, at: 0)
            reload()
            phase = .idle
        } catch {
            spool?.delete()
            captions.hide()
            finishDevSession()
            PerfRecorder.shared.recordError(error, area: "calls")
            phase = .failed(error.localizedDescription)
        }
        tasks = []
        mic = nil
        tap = nil
        spool = nil
        liveCaptions = nil
    }

    /// The app channel's spooled recording (memory-mapped read), off the main actor.
    @concurrent
    private nonisolated static func spooledAudio(_ spool: TemporaryAudioSpool?) async throws -> [Float] {
        try spool?.samples() ?? []
    }

    /// Writes the transcript and indexes it for search (file and SQLite I/O), off the main actor.
    @concurrent
    private nonisolated static func persist(_ transcript: CallTranscript, archive: CallArchive) async throws {
        try archive.save(transcript)
    }

    /// The audio of `app`: its process, or for a browser all system audio except Soroka — the bundle-ID tap
    /// (helpers/WebKit) delivers no audio on macOS 27 (Bench/README findings); `captionsBundleTap` re-enables it for
    /// experiments.
    private static func makeTap(for app: CallDetector.ActiveCall) -> ProcessTapCapture {
        guard CallDetector.isBrowser(app.bundleID) else { return ProcessTapCapture(processIDs: [app.pid]) }
        return UserDefaults.standard.bool(forKey: SettingsKey.captionsBundleTap)
            ? ProcessTapCapture(processIDs: [], bundleIDs: CallDetector.browserAudioBundleIDs(for: app.bundleID))
            : ProcessTapCapture(processIDs: [])
    }

    /// Copies the turns pass progress from `box` into `postCall` every 0.25 s (calm UI, ≤ 4 Hz) until cancelled.
    private func samplePostCall(_ box: PostCallProgressBox) -> Task<Void, Never> {
        Task { [weak self] in
            var last: CallFinalPass.Progress?
            while !Task.isCancelled {
                if let p = box.value, p != last, let self, var status = self.postCall {
                    last = p
                    if status.passStartedAt == nil { status.passStartedAt = .now }
                    switch p.stage {
                    case .identifying: status.stage = .identifying(done: p.turnsDone, total: p.turnsTotal)
                    case .recognizing(let language): status.stage = .recognizing(language, done: p.turnsDone, total: p.turnsTotal)
                    }
                    status.passFraction = p.fraction
                    status.fraction = PostCallStatus.overall(status.stage, passFraction: p.fraction)
                    self.postCall = status
                }
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
    }

    /// Speaker turns for the post-call pass by the `speakers.offline` route: Nemotron 3 Diarization offline
    /// (`nemotron_diar_very_low_pal6`, 79 MB, pinned in Bench/cells.json; `offline_fp16` if routed); nil when not installed
    /// (the live "Собеседники" segments are kept).
    private func finalPassTurns(_ audio: [Float]) async throws -> [SpeakerTurn]? {
        guard let route = Routing.route(.speakersOffline), route.choice.engine == "nemotron_diar" else { return nil }
        callLog.info("post-call speakers: \(route.label, privacy: .public)")
        let diarizer = try await NemotronDiarizer(directory: Routing.directory(route.choice),
                                                  file: route.choice.string("file") ?? ModelLocator.nemotronOfflineFile,
                                                  computeUnit: Routing.computeUnit(route.choice))
        return try await CallFinalPass.diarize(audio, nemotron: diarizer, bridge: route.choice.double("bridge") ?? 1.0)
    }

    func search(_ query: String) {
        searchResults = archive.search(query)
    }

    /// Saves an edited transcript (title, speaker names) and shows it in the list.
    func save(_ transcript: CallTranscript) throws {
        try archive.save(transcript)
        if let i = transcripts.firstIndex(where: { $0.id == transcript.id }) { transcripts[i] = transcript }
    }

    /// Deletes a stored call and drops it from the list and the search results.
    func delete(_ id: UUID) throws {
        try archive.delete(id)
        transcripts.removeAll { $0.id == id }
        searchResults.removeAll { $0.callID == id }
    }

    /// Deletes every stored call (developer settings), then reloads the list and clears the search.
    func deleteAll() throws {
        defer {
            reload()
            search("")
        }
        try archive.deleteAll()
    }

}

extension CallDetector.ActiveCall {
    /// The app's name as the user sees it (menu items, the recorded call's app): the running app's name, else the
    /// installed app's, else the bundle ID.
    @MainActor var displayName: String {
        NSRunningApplication(processIdentifier: pid)?.localizedName
            ?? NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID).map { FileManager.default.displayName(atPath: $0.path) }
            ?? bundleID
    }
}
