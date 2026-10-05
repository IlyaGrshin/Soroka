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
private let callLog = Logger(subsystem: "com.soroka.app", category: "calls")

@MainActor @Observable
final class CallController {
    enum Phase: Equatable {
        case idle
        case recording(app: String)
        /// Live captions of an app's audio only: no microphone, nothing recorded or stored.
        case captioning(app: String)
        case processing
        case failed(String)
    }

    var phase: Phase = .idle
    /// A call app currently using the microphone (offered in the menu when not recording).
    var detected: CallDetector.ActiveCall?
    /// Persisted in `SettingsKey.captionsEnabled` (default on). Setting it from outside (SorokaApp still injects
    /// the stored value at launch) just rewrites the same value.
    var captionsEnabled = UserDefaults.standard.object(forKey: SettingsKey.captionsEnabled) as? Bool ?? true {
        didSet { UserDefaults.standard.set(captionsEnabled, forKey: SettingsKey.captionsEnabled) }
    }
    var autoStart = UserDefaults.standard.bool(forKey: SettingsKey.autoStartCallRecording) {
        didSet { UserDefaults.standard.set(autoStart, forKey: SettingsKey.autoStartCallRecording) }
    }
    /// Live captions language, "auto" (default: detected from the first speech and per speaker) | "ru" | "en";
    /// stored in `SettingsKey.captionsLanguage` (also written by Settings via `@AppStorage`, so it is read from the
    /// defaults each time).
    var captionsLanguage: String {
        get {
            access(keyPath: \.captionsLanguage)
            return UserDefaults.standard.string(forKey: SettingsKey.captionsLanguage) ?? "auto"
        }
        set {
            withMutation(keyPath: \.captionsLanguage) {
                UserDefaults.standard.set(newValue, forKey: SettingsKey.captionsLanguage)
            }
        }
    }
    /// Calls list, newest first: placeholders built from `CallMetadata` (no segments, `isPlaceholder`), plus full
    /// transcripts the browser saved back after an edit. Load the full transcript with `loadTranscript(_:)`.
    var transcripts: [CallTranscript] = []
    /// The list as metadata (title, app, date, duration, speakers).
    var callList: [CallMetadata] { transcripts.map(CallMetadata.init) }
    /// True while the list is being (re)loaded off the main thread.
    private(set) var isLoadingList = false
    private var listGeneration = 0

    let store = CallStore()
    let index = try? CallIndex()
    var searchResults: [CallIndex.Hit] = []
    private let captions = CaptionsPanel()
    private var mic: MicSource?
    private var tap: ProcessTapCapture?
    private var tasks: [Task<[TranscriptSegment], Error>] = []
    private var captionTask: Task<Void, Never>?
    private var diarizationTask: Task<Void, Never>?
    private var spoolTask: Task<Void, Never>?
    private var spool: TemporaryAudioSpool?
    private var startedAt = Date()
    private var appName = ""
    private var detectTimer: Timer?
    /// Per-language recognizers of calls (RU: GigaAM e2e_rnnt, EN: Parakeet Unified; Ultra only if neither).
    private var recognizers: CallRecognizers?
    /// RU engine (captions + calls), kept loaded between calls.
    private var captionEngine: GigaAMRNNTEngine?
    /// EN engine (captions + calls), kept loaded between calls.
    private var englishEngine: ParakeetEngine?
    /// The running captions (auto mode receives speaker labels).
    private var liveCaptions: LiveCaptions?
    /// pyannote models for live speaker labels, kept loaded between calls.
    private var labellerModel: PyannoteDiarizer?
    private var nemotron: NemotronDiarizer?
    /// Asset file of the loaded `nemotron` (the route can switch it, e.g. under memory pressure).
    private var nemotronFile: String?

    init() {
        reload()
        detectTimer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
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
        let store = store, index = index
        let list = await Task.detached(priority: .userInitiated) { store.listMetadata(index: index).map(\.placeholder) }.value
        guard generation == listGeneration else { return }
        transcripts = list
        isLoadingList = false
    }

    /// Full transcript of a stored call, decoded off the main thread.
    func loadTranscript(_ id: UUID) async throws -> CallTranscript {
        let store = store
        return try await Task.detached(priority: .userInitiated) { try store.load(id) }.value
    }

    private var missingSince: Date?

    private func poll() {
        detected = CallDetector.activeCalls().first
        if autoStart, phase == .idle, let call = detected { Task { await start(call) } }
        // Auto-stop only in auto mode and only after the app has not used the mic for a while
        // (muting in the call app can briefly release the input).
        if autoStart, case .recording = phase {
            if detected == nil {
                missingSince = missingSince ?? Date()
                if Date().timeIntervalSince(missingSince!) > 15 { Task { await stop() } }
            } else {
                missingSince = nil
            }
        }
    }

    /// GigaAM e2e_rnnt (Russian: captions and calls, routed `captions/ru`), loaded once; nil if not installed.
    private func russianEngine() async throws -> GigaAMRNNTEngine? {
        if captionEngine == nil, let route = Routing.route(.captions, .ru), route.choice.engine == "gigaam_v3_e2e_rnnt" {
            let engine = try Routing.makeRNNT(route.choice)
            try await engine.prepare()
            captionEngine = engine
        }
        guard let engine = captionEngine else { return nil }
        // Same vocabulary as dictation (own terms + replacement sources).
        let phrases = Vocabulary().phrases()
        _ = await Task.detached(priority: .userInitiated) { engine.setBiasPhrases(phrases) }.value
        return engine
    }

    /// Parakeet Unified (English: captions and calls, routed `captions/en`), loaded once; nil if not installed.
    private func englishRecognizer() async throws -> ParakeetEngine? {
        if englishEngine == nil, let route = Routing.route(.captions, .en), route.choice.engine == "parakeet_unified_en" {
            let engine = try ParakeetEngine(modelURL: Routing.url(route.choice), quantization: route.choice.variant,
                                            encoderUnit: Routing.computeUnit(route.choice))
            try await engine.prepare()
            englishEngine = engine
        }
        return englishEngine
    }

    /// Calls: GigaAM e2e_rnnt for Russian, Parakeet Unified for English, the language decided per channel / speaker
    /// (`LanguageIdentifier`); when neither is installed, the `postCall` route's fallback (Parakeet Ultra — RU+EN in
    /// one model — or GigaAM ctc).
    private func makeRecognizers() async throws -> CallRecognizers {
        let ru = try await russianEngine(), en = try await englishRecognizer()
        if ru != nil || en != nil { return CallRecognizers(ru: ru, en: en) }
        guard let route = Routing.route(.postCall, .ru) ?? Routing.route(.postCall, .en) else {
            throw SorokaError.modelNotFound("модель распознавания")
        }
        let fallback = try Routing.makeASR(route.choice)
        try await fallback.prepare()
        return CallRecognizers(ru: nil, en: nil, fallback: fallback)
    }

    /// Live captions by the `captionsLanguage` user default: "auto" (default) — language ID on the first speech and
    /// per new speaker, then GigaAM or Parakeet streaming (`LiveCaptions.AutoLanguage`); "ru" — GigaAM e2e_rnnt
    /// buffered streaming; "en" — Parakeet Unified. Models, the RU hop and the EN latency come from the routing table
    /// (`captionsHop` user default overrides the hop). Falls back to the installed one if a model is missing.
    private func makeCaptions() async throws -> LiveCaptions? {
        let language = captionsLanguage
        let ruRoute = Routing.route(.captions, .ru), enRoute = Routing.route(.captions, .en)
        let hop = UserDefaults.standard.object(forKey: "captionsHop") != nil
            ? UserDefaults.standard.double(forKey: "captionsHop") : ruRoute?.choice.double("hop") ?? 0.32
        let latency = enRoute?.choice.string("latency").flatMap(ParakeetEngine.StreamingLatency.init(rawValue:)) ?? .ms560
        let ru = language == "en" && enRoute != nil ? nil : try await russianEngine()
        let en = language == "ru" && ru != nil ? nil : try await englishRecognizer()
        if let ru, let en {
            var auto = LiveCaptions.AutoLanguage(ru: ru, en: en, streamVAD: try await makeVAD(), speechVAD: try await makeVAD())
            auto.hop = hop
            auto.latency = latency
            return LiveCaptions(auto: auto)
        }
        if let ru { return LiveCaptions(engine: ru, hop: hop, vad: try await makeVAD()) }
        if let en { return LiveCaptions(engine: en, latency: latency) }
        return nil
    }

    /// Live speaker labeller by the `liveDiarizer` user default: "nemotron" (default, Nemotron 3 Diarization), "embedding" ( pyannote segmentation +
    /// WeSpeaker embeddings clustered online — separates similar voices on one channel) or "lseend" (LS-EEND,
    /// smoothed: cheaper, but merges hosts recorded together). Falls back to the other one if models are missing.
    private func makeSpeakerLabeller() async -> (any LiveSpeakerLabeller)? {
        let choice = UserDefaults.standard.string(forKey: SettingsKey.liveDiarizer) ?? "nemotron"
        let preferLSEEND = choice == "lseend"
        do {
            // Default: the `speakers.live` route — Nemotron 3 Diarization (best on Russian conversations; ~20 ms per
            // 0.72 s step on the ANE), its fallbacks embedding / LS-EEND below.
            if choice == "nemotron", let route = Routing.route(.speakersLive), route.choice.engine == "nemotron_diar" {
                let file = route.choice.string("file") ?? "nemotron_diar_low_pal6.aimodel"
                if nemotron == nil || nemotronFile != file {
                    nemotron = try await NemotronDiarizer(directory: Routing.directory(route.choice), file: file,
                                                          computeUnit: Routing.computeUnit(route.choice))
                    nemotronFile = file
                }
                if let nemotron {
                    callLog.info("live speakers: Nemotron (\(nemotron.config.latencySeconds, format: .fixed(precision: 2)) s latency)")
                    return try NemotronLabeller(diarizer: nemotron)
                }
            }
            if !preferLSEEND || ModelLocator.lsEEND() == nil, let dir = ModelLocator.pyannoteDirectory() {
                if labellerModel == nil { labellerModel = try await PyannoteDiarizer(directory: dir) }
                if let model = labellerModel { return EmbeddingLabeller(model: model) }
            }
            if let ls = ModelLocator.lsEEND() {
                return try LSEENDLabeller(diarizer: try await LSEENDDiarizer(directory: ls.directory, file: ls.file))
            }
        } catch {
            callLog.error("live speaker labels unavailable: \(String(describing: error), privacy: .public)")
        }
        return nil
    }

    /// Feeds `chunks` to the labeller off the main actor; confirmed labels go to the captions panel and to the
    /// captions themselves (auto language: re-checked per speaker).
    private func labelSpeakers(_ labeller: any LiveSpeakerLabeller, _ chunks: AsyncStream<AudioChunk>) -> Task<Void, Never> {
        let panel = captions
        let live = liveCaptions
        return Task.detached(priority: .userInitiated) {
            await LiveSpeakerLabelling.run(labeller, chunks) { labels in
                await live?.addSpeakerLabels(labels)
                await MainActor.run { panel.addSpeakerLabels(labels) }
            }
        }
    }

    private func makeVAD() async throws -> any VoiceActivityDetector {
        try await Routing.makeVAD()
    }

    func start(_ call: CallDetector.ActiveCall) async {
        switch phase {
        case .idle, .failed: break
        case .recording, .captioning, .processing: return
        }
        do {
            let recognizers: CallRecognizers
            if let loaded = self.recognizers { recognizers = loaded } else { recognizers = try await makeRecognizers() }
            self.recognizers = recognizers
            appName = NSRunningApplication(processIdentifier: call.pid)?.localizedName ?? call.bundleID
            startedAt = Date()
            let mic = MicSource(preRollSeconds: 0)
            // Browsers: tap the browser's audio processes by bundle ID (helpers/WebKit play the call audio);
            // if none are found, fall back to all system audio except Soroka.
            let tap = CallDetector.isBrowser(call.bundleID)
                ? ProcessTapCapture(processIDs: [], bundleIDs: CallDetector.browserAudioBundleIDs(for: call.bundleID))
                : ProcessTapCapture(processIDs: [call.pid])
            let micStream = try await mic.startCapture()
            let tapStreams = AudioTee.split(try await tap.startCapture(), into: 4)
            let spool = try TemporaryAudioSpool()
            // Each channel decides its language from its own speech (the mic "Я" separately from the app).
            let me = CallTranscriber(speaker: .me, engine: LanguageRoutedEngine(recognizers), vad: try await makeVAD(), language: nil)
            let others = CallTranscriber(speaker: .others, engine: LanguageRoutedEngine(recognizers), vad: try await makeVAD(),
                                         language: nil)
            tasks = [Task { try await me.run(micStream) }, Task { try await others.run(tapStreams[0]) }]
            spoolTask = Task { await spool.consume(tapStreams[1]) }
            if captionsEnabled, let live = try await makeCaptions() {
                liveCaptions = live
                let panel = captions
                panel.show()
                captionTask = Task {
                    try? await live.run(tapStreams[2]) { update in
                        await MainActor.run { panel.update(update) }
                    }
                }
            } else {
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
            phase = .recording(app: appName)
        } catch {
            phase = .failed(String(describing: error))
        }
    }

    /// Live captions for whatever `app` plays (a video, a stream): only the app's audio is tapped, the microphone
    /// stays off, and no audio or text is kept after `stopCaptions()`.
    func startCaptions(_ app: CallDetector.ActiveCall) async {
        switch phase {
        case .idle, .failed: break
        case .recording, .captioning, .processing: return
        }
        do {
            guard let live = try await makeCaptions() else { throw SorokaError.modelNotFound("модель субтитров") }
            liveCaptions = live
            let name = NSRunningApplication(processIdentifier: app.pid)?.localizedName ?? app.bundleID
            // Diagnostic: all system audio except Soroka (the bundle-ID tap on Safari delivered no IO callbacks).
            let tap = UserDefaults.standard.bool(forKey: "captionsBundleTap") && CallDetector.isBrowser(app.bundleID)
                ? ProcessTapCapture(processIDs: [], bundleIDs: CallDetector.browserAudioBundleIDs(for: app.bundleID))
                : CallDetector.isBrowser(app.bundleID) ? ProcessTapCapture(processIDs: []) : ProcessTapCapture(processIDs: [app.pid])
            callLog.info("captions: tapping \(app.bundleID, privacy: .public) → \(tap.bundleIDs.joined(separator: ","), privacy: .public) pids \(tap.processIDs, privacy: .public)")
            let streams = AudioTee.split(try await tap.startCapture(), into: 3)
            Task {
                try? await Task.sleep(for: .seconds(2))
                callLog.info("captions: IO callbacks after 2 s: \(tap.ioCallbacks.count)")
            }
            // Input level, every ~2 s: silence here means the tap gets no audio (e.g. system audio access missing).
            Task {
                var sum: Float = 0, count = 0
                for await chunk in streams[2] {
                    for x in chunk.samples { sum += x * x }
                    count += chunk.samples.count
                    if count >= 32_000 {
                        callLog.info("captions: input level \(10 * log10(max(sum / Float(count), 1e-12)), format: .fixed(precision: 1)) dBFS")
                        sum = 0; count = 0
                    }
                }
            }
            let panel = captions
            panel.show()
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
            self.tap = tap
            phase = .captioning(app: name)
        } catch {
            phase = .failed(String(describing: error))
        }
    }

    func stopCaptions() async {
        guard case .captioning = phase else { return }
        await tap?.stopCapture()
        await captionTask?.value
        await diarizationTask?.value
        captions.flush()
        captions.hide()
        tap = nil
        captionTask = nil
        diarizationTask = nil
        liveCaptions = nil
        phase = .idle
    }

    func stop() async {
        if case .captioning = phase { return await stopCaptions() }
        guard case .recording = phase else { return }
        phase = .processing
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
            var transcript = CallTranscript(startedAt: startedAt, duration: duration, app: appName, language: nil,
                                            engine: recognizers?.variantKey ?? "unknown", segments: segments)
            // Final pass: speaker turns of the app channel (Nemotron offline, else pyannote), each speaker's language,
            // per-turn recognition (falls back to the live "Собеседники" segments).
            let audio = try spool?.samples() ?? []
            if let recognizers, !audio.isEmpty, let turns = try await finalPassTurns(audio) {
                let remote = try await CallFinalPass.transcribeByTurns(audio, turns: turns, recognizers: recognizers)
                if !remote.isEmpty {
                    transcript = CallTranscript(id: transcript.id, startedAt: startedAt, duration: duration, app: appName,
                                                language: nil, engine: transcript.engine,
                                                segments: segments.filter { $0.speaker == .me } + remote)
                }
            }
            spool?.delete()
            _ = try store.save(transcript)
            try? index?.index(transcript, fileDate: store.fileDate(transcript.id))
            transcripts.insert(CallMetadata(transcript).placeholder, at: 0)
            reload()
            phase = .idle
        } catch {
            spool?.delete()
            captions.hide()
            phase = .failed(String(describing: error))
        }
        tasks = []
        mic = nil
        tap = nil
        spool = nil
        liveCaptions = nil
    }

    /// Speaker turns for the post-call pass by the `speakers.offline` route: Nemotron 3 Diarization offline
    /// (`nemotron_diar_offline_fp16`; the 79 MB streaming asset under memory pressure), else pyannote; nil when
    /// neither is installed.
    private func finalPassTurns(_ audio: [Float]) async throws -> [SpeakerTurn]? {
        guard let route = Routing.route(.speakersOffline) else { return nil }
        callLog.info("post-call speakers: \(route.label, privacy: .public)")
        switch route.choice.engine {
        case "nemotron_diar":
            let diarizer = try await NemotronDiarizer(directory: Routing.directory(route.choice),
                                                      file: route.choice.string("file") ?? ModelLocator.nemotronOfflineFile,
                                                      computeUnit: Routing.computeUnit(route.choice))
            return try await CallFinalPass.diarize(audio, nemotron: diarizer, bridge: route.choice.double("bridge") ?? 0.5)
        case "pyannote_community_1":
            return try await PyannoteDiarizer(directory: Routing.directory(route.choice)).diarize(CallFinalPass.diarizationInput(audio))
        default:
            return nil
        }
    }

    func search(_ query: String) {
        searchResults = query.trimmingCharacters(in: .whitespaces).isEmpty ? [] : ((try? index?.search(query)) ?? [])
    }

    /// Exports a call; a list placeholder is replaced by the stored transcript first.
    func export(_ call: CallTranscript, as format: ExportFormat) {
        guard let transcript = call.isPlaceholder ? try? store.load(call.id) : call else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Звонок \(transcript.startedAt.formatted(date: .numeric, time: .shortened)).\(format.rawValue)"
            .replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        guard panel.runModal() == .OK, let url = panel.url,
              let text = try? TranscriptExport.render(transcript, as: format) else { return }
        try? text.write(to: url, atomically: true, encoding: .utf8)
    }
}
