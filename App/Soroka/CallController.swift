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
@MainActor @Observable
final class CallController {
    enum Phase: Equatable {
        case idle
        case recording(app: String)
        case processing
        case failed(String)
    }

    var phase: Phase = .idle
    /// A call app currently using the microphone (offered in the menu when not recording).
    var detected: CallDetector.ActiveCall?
    var captionsEnabled = true
    var autoStart = UserDefaults.standard.bool(forKey: "autoStartCallRecording") {
        didSet { UserDefaults.standard.set(autoStart, forKey: "autoStartCallRecording") }
    }
    var transcripts: [CallTranscript] = []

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

    init() {
        reload()
        detectTimer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
    }

    func reload() {
        transcripts = store.list().compactMap { try? store.load($0) }.sorted { $0.startedAt > $1.startedAt }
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
        let language = UserDefaults.standard.string(forKey: "captionsLanguage") ?? "ru"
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

    private func makeVAD() async throws -> any VoiceActivityDetector {
        if let url = ModelLocator.sileroVAD() { return try await SileroVAD(modelURL: url) }
        return EnergyVAD()
    }

    func start(_ call: CallDetector.ActiveCall) async {
        switch phase {
        case .idle, .failed: break
        case .recording, .processing: return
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
                        await MainActor.run { panel.update(committed: update.committed, volatile: update.volatile) }
                    }
                }
            } else {
                Task { for await _ in tapStreams[2] {} } // drain
            }
            // Live speaker changes for captions (LS-EEND, 100 ms steps); the post-call pass re-labels precisely.
            if captionsEnabled, let ls = ModelLocator.lsEEND() {
                let diarizer = try await LSEENDDiarizer(directory: ls.directory, file: ls.file)
                let stream = try diarizer.makeStream()
                let panel = captions
                diarizationTask = Task {
                    for await chunk in tapStreams[3] {
                        guard let frames = try? await stream.feed(chunk.samples), let last = frames.last else { continue }
                        let active = last.indices.filter { last[$0] > 0.5 }
                        if let speaker = active.max(by: { last[$0] < last[$1] }) {
                            await MainActor.run { panel.setSpeaker(speaker) }
                        }
                    }
                }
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

    func stop() async {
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
                let turns = try await PyannoteDiarizer(directory: dir).diarize(audio)
                let remote = try await CallFinalPass.transcribeByTurns(audio, turns: turns, engine: engine, language: nil)
                if !remote.isEmpty {
                    transcript = CallTranscript(id: transcript.id, startedAt: startedAt, duration: duration, app: appName,
                                                language: nil, engine: transcript.engine,
                                                segments: segments.filter { $0.speaker == .me } + remote)
                }
            }
            spool?.delete()
            _ = try store.save(transcript)
            try? index?.index(transcript)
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

    func export(_ transcript: CallTranscript, as format: ExportFormat) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Звонок \(transcript.startedAt.formatted(date: .numeric, time: .shortened)).\(format.rawValue)"
            .replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        guard panel.runModal() == .OK, let url = panel.url,
              let text = try? TranscriptExport.render(transcript, as: format) else { return }
        try? text.write(to: url, atomically: true, encoding: .utf8)
    }
}
