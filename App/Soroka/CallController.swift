import os
import AppKit
import Observation
import SorokaAudio
import SorokaCalls
import SorokaCore
import SorokaInference
import SorokaMetrics

/// Records a call: mic = "Я", call app audio = "Собеседники" (process tap). Live: per-role transcription +
/// RU/EN captions (`captionsLanguage`); after stop: diarization of the app channel → per-turn recognition →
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
    /// Live captions language, "ru" (default) | "en"; stored in `SettingsKey.captionsLanguage` (also written by
    /// Settings via `@AppStorage`, so it is read from the defaults each time).
    var captionsLanguage: String {
        get {
            access(keyPath: \.captionsLanguage)
            return UserDefaults.standard.string(forKey: SettingsKey.captionsLanguage) ?? "ru"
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
    private var engine: (any ASREngine)?
    /// RU captions engine, kept loaded between calls.
    private var captionEngine: GigaAMRNNTEngine?
    /// pyannote models for live speaker labels, kept loaded between calls.
    private var labellerModel: PyannoteDiarizer?
    private var nemotron: NemotronDiarizer?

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

    /// Calls are transcribed with Parakeet Ultra when installed (RU+EN in one model), else the dictation engine.
    private func makeEngine() throws -> any ASREngine {
        if let ultra = ModelLocator.parakeetUltra() {
            return try ParakeetEngine(modelURL: ultra.url, quantization: ultra.quantization, encoderUnit: .neuralEngine)
        }
        guard let giga = ModelLocator.gigaAM() else { throw SorokaError.modelNotFound("модель распознавания") }
        return try GigaAMEngine(modelURL: giga.url, quantization: giga.quantization,
                                computeUnit: giga.quantization == "fp16_ane" ? .neuralEngine : .cpu)
    }

    /// Live captions engine by the `captionsLanguage` user default: "ru" (default) — GigaAM e2e_rnnt buffered
    /// streaming (`captionsHop` seconds, default 0.32), "en" — Parakeet Unified. Falls back to the other one if
    /// the preferred model is not installed.
    private func makeCaptions() async throws -> LiveCaptions? {
        let language = captionsLanguage
        let ru = ModelLocator.gigaAMRNNT()
        let en = ModelLocator.parakeetUnified()
        if let dir = ru, language != "en" || en == nil {
            if captionEngine == nil {
                let engine = try GigaAMRNNTEngine(directory: dir, encoderUnit: .neuralEngine,
                                                  stepDirectory: ModelLocator.modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused"))
                try await engine.prepare()
                captionEngine = engine
            }
            guard let engine = captionEngine else { return nil }
            // Same vocabulary as dictation (own terms + replacement sources).
            let phrases = Vocabulary().phrases()
            _ = await Task.detached(priority: .userInitiated) { engine.setBiasPhrases(phrases) }.value
            let hop = UserDefaults.standard.object(forKey: "captionsHop") != nil
                ? UserDefaults.standard.double(forKey: "captionsHop") : 0.32
            return LiveCaptions(engine: engine, hop: hop, vad: try await makeVAD())
        }
        guard let unified = en else { return nil }
        let engine = try ParakeetEngine(modelURL: unified.url, quantization: unified.quantization, encoderUnit: .neuralEngine)
        return LiveCaptions(engine: engine)
    }

    /// Live speaker labeller by the `liveDiarizer` user default: "nemotron" (default, Nemotron 3 Diarization), "embedding" ( pyannote segmentation +
    /// WeSpeaker embeddings clustered online — separates similar voices on one channel) or "lseend" (LS-EEND,
    /// smoothed: cheaper, but merges hosts recorded together). Falls back to the other one if models are missing.
    private func makeSpeakerLabeller() async -> (any LiveSpeakerLabeller)? {
        let choice = UserDefaults.standard.string(forKey: SettingsKey.liveDiarizer) ?? "nemotron"
        let preferLSEEND = choice == "lseend"
        do {
            // Default: Nemotron 3 Diarization (best on Russian conversations; ~20 ms per 0.72 s step on the ANE).
            if choice == "nemotron", let dir = ModelLocator.nemotronDiarization() {
                if nemotron == nil { nemotron = try await NemotronDiarizer(directory: dir, file: "nemotron_diar_low_pal6.aimodel") }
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

    /// Feeds `chunks` to the labeller off the main actor; confirmed labels go to the captions panel.
    private func labelSpeakers(_ labeller: any LiveSpeakerLabeller, _ chunks: AsyncStream<AudioChunk>) -> Task<Void, Never> {
        let panel = captions
        return Task.detached(priority: .userInitiated) {
            await LiveSpeakerLabelling.run(labeller, chunks) { labels in
                await MainActor.run { panel.addSpeakerLabels(labels) }
            }
        }
    }

    private func makeVAD() async throws -> any VoiceActivityDetector {
        if let url = ModelLocator.sileroVAD() { return try await SileroVAD(modelURL: url) }
        return EnergyVAD()
    }

    func start(_ call: CallDetector.ActiveCall) async {
        switch phase {
        case .idle, .failed: break
        case .recording, .captioning, .processing: return
        }
        do {
            let engine = try engine ?? makeEngine()
            if self.engine == nil { try await engine.prepare(); self.engine = engine }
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
            let me = CallTranscriber(speaker: .me, engine: engine, vad: try await makeVAD(), language: nil)
            let others = CallTranscriber(speaker: .others, engine: engine, vad: try await makeVAD(), language: nil)
            tasks = [Task { try await me.run(micStream) }, Task { try await others.run(tapStreams[0]) }]
            spoolTask = Task { await spool.consume(tapStreams[1]) }
            if captionsEnabled, let live = try await makeCaptions() {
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
                                            engine: engine?.descriptor.variantKey ?? "unknown", segments: segments)
            // Final pass: per-speaker recognition of the app channel (falls back to live "Собеседники" segments).
            if let dir = ModelLocator.pyannoteDirectory(), let spool, let engine {
                let audio = try spool.samples()
                let turns = try await PyannoteDiarizer(directory: dir).diarize(CallFinalPass.diarizationInput(audio))
                let remote = try await CallFinalPass.transcribeByTurns(audio, turns: turns, engine: engine, language: nil)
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
