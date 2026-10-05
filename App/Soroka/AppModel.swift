import AppKit
import Observation
import CoreAI
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaInput
import SorokaMetrics
import SorokaPipelines
import SorokaText

/// App-wide state and the push-to-talk controller.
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

    var phase: Phase = .starting
    var micGranted = false
    var inputMonitoringGranted = false
    var accessibilityGranted = false
    var modelDescription = "—"
    var lastText = ""
    var lastLatencyMs: Double?
    var removeFillers = true
    var metrics: [String: LatencyHistogram.Summary] = [:]
    let vocabulary = Vocabulary()

    private let mic = MicSource()
    private let hotkey = FnKeyMonitor()
    private let inserter = TextInserter()
    private let hud = PartialHUD()
    private var engine: (any ASREngine)?
    /// The RU dictation engine when it supports phrase boosting (GigaAM e2e_rnnt).
    private var biasEngine: GigaAMRNNTEngine?
    private var lastBiasPhrases: [String] = []
    private var pipeline: DictationPipeline?
    private var hotkeyTask: Task<Void, Never>?
    private var pressTrace: TraceContext?
    /// Inserts finalized segments into the focused field while the key is held.
    private var insertionTask: Task<Timestamp?, Never>?

    var menuBarSymbol: String {
        switch phase {
        case .listening: "waveform.circle.fill"
        case .processing: "ellipsis.circle"
        case .failed, .needsSetup: "exclamationmark.circle"
        default: "waveform"
        }
    }

    init() {
        Task { await start() }
    }

    func refreshPermissions() {
        inputMonitoringGranted = FnKeyMonitor.hasPermission
        accessibilityGranted = TextInserter.hasAccessibilityPermission
    }

    func start() async {
        micGranted = await MicSource.requestPermission()
        refreshPermissions()
        guard micGranted, inputMonitoringGranted, accessibilityGranted else {
            phase = .needsSetup
            return
        }
        do {
            let engine = try makeEngine()
            try await engine.prepare()
            self.engine = engine
            biasEngine = engine as? GigaAMRNNTEngine
            await updateBias()
            modelDescription = engine.descriptor.variantKey
            try mic.warmUp()
            let vad: any VoiceActivityDetector
            if let silero = ModelLocator.sileroVAD() { vad = try await SileroVAD(modelURL: silero) } else { vad = EnergyVAD() }
            // Experimental semantic end of utterance: `defaults write com.soroka.app turnDetection -bool YES`.
            var turnDetector: (any TurnDetector)?
            if UserDefaults.standard.bool(forKey: "turnDetection"), let url = ModelLocator.smartTurn() {
                turnDetector = try await SmartTurnDetector(modelURL: url)
            }
            pipeline = DictationPipeline(engine: engine, source: mic, vad: vad, turnDetector: turnDetector)
            try hotkey.start()
            listenForHotkey()
            phase = .ready
        } catch {
            phase = .failed(String(describing: error))
        }
    }

    /// Dictation engine: `dictationEngine` user default ("gigaam-rnnt" default | "gigaam" (ctc) | "parakeet").
    /// GigaAM e2e_rnnt won the RU duel on all three real-speech sets.
    private func makeEngine() throws -> any ASREngine {
        let preferred = UserDefaults.standard.string(forKey: "dictationEngine") ?? "gigaam-rnnt"
        if preferred == "parakeet", let found = ModelLocator.parakeetUltra() {
            return try ParakeetEngine(modelURL: found.url, quantization: found.quantization, encoderUnit: .neuralEngine)
        }
        if preferred == "gigaam-rnnt", let dir = ModelLocator.gigaAMRNNT() {
            // Swift greedy decoder weights (rnnt_step_weights.f16), if linked by Tools/install_dev_models.sh.
            return try GigaAMRNNTEngine(directory: dir, encoderUnit: .neuralEngine,
                                        stepDirectory: ModelLocator.modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused"))
        }
        guard let found = ModelLocator.gigaAM() else {
            throw SorokaError.modelNotFound("распознавание (\(ModelLocator.modelsDirectory.path))")
        }
        // Static-shape asset → Neural Engine; dynamic assets run fastest on CPU (ANE re-specializes per length).
        return try GigaAMEngine(modelURL: found.url, quantization: found.quantization,
                                computeUnit: found.quantization == "fp16_ane" ? .neuralEngine : .cpu)
    }

    func requestInputMonitoring() {
        FnKeyMonitor.requestPermission()
        refreshPermissions()
    }

    func requestAccessibility() {
        TextInserter.requestAccessibilityPermission()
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

    private func handle(_ event: HotkeyEvent) async {
        guard let pipeline else { return }
        switch event {
        case let .pressed(eventTime, callbackTime):
            guard phase == .ready else { return }
            var trace = TraceContext()
            trace.mark(.hotkeyDown, at: eventTime)
            trace.mark(.hotkeyCallback, at: callbackTime)
            pressTrace = trace
            var options = DictationOptions()
            options.removeFillers = removeFillers
            options.turnDetection = UserDefaults.standard.bool(forKey: "turnDetection")
            if UserDefaults.standard.object(forKey: "turnThreshold") != nil {
                options.turnThreshold = UserDefaults.standard.float(forKey: "turnThreshold")
            }
            await pipeline.setOptions(options)
            do {
                let events = try await pipeline.begin(trace: trace)
                let inserter = inserter
                let hud = hud
                insertionTask = Task { @MainActor in
                    var lastInserted: Timestamp?
                    for await event in events {
                        switch event {
                        case .partial(let text):
                            hud.show(text)
                        case .segment(let segment):
                            hud.hide()
                            // Context left of the cursor already includes earlier segments (spacing, capitalization).
                            let text = InsertionFormatter.format(vocabulary.replacements.apply(segment.text),
                                                                 precedingText: inserter.precedingText())
                            let result = await inserter.insert(text)
                            PerfRecorder.shared.record("dictation.segment_insert_ms",
                                                       segment.cutAt.milliseconds(to: result.completedAt))
                            lastInserted = result.completedAt
                        }
                    }
                    hud.hide()
                    return lastInserted
                }
                phase = .listening
                // Names/terms from the field being edited; the first segment is ≥ 1.5 s away, so this is off the critical path.
                await updateBias(context: vocabulary.useFieldText ? ContextTerms.extract(from: inserter.focusedText() ?? "") : [])
            } catch {
                phase = .failed(String(describing: error))
            }
        case let .released(eventTime, _):
            guard phase == .listening else { return }
            phase = .processing
            var release = TraceContext()
            release.mark(.hotkeyUp, at: eventTime)
            do {
                let result = try await pipeline.end(trace: release)
                var trace = result.trace
                // Segments were inserted as they were recognized; wait for the last one to land.
                if let last = await insertionTask?.value { trace.mark(.inserted, at: Swift.max(last, trace.time(of: .postProcessed) ?? last)) }
                else { trace.mark(.inserted) }
                insertionTask = nil
                PerfRecorder.shared.record(trace)
                lastText = vocabulary.replacements.apply(result.text)
                lastLatencyMs = trace.milliseconds(.endToEnd)
                metrics = PerfRecorder.shared.snapshot()
            } catch {
                lastText = "Ошибка: \(error)"
            }
            phase = .ready
        case .cancelled:
            guard phase == .listening else { return }
            // Fn+key chord: stop capturing. Segments already inserted stay (the app's undo removes them).
            _ = try? await pipeline.end(trace: TraceContext())
            _ = await insertionTask?.value
            insertionTask = nil
            phase = .ready
        }
    }

    /// Rebuilds the recognizer's phrase-boosting tree when the phrase list changed (off the main thread).
    func updateBias(context: [String] = []) async {
        guard let biasEngine else { return }
        let phrases = vocabulary.phrases(context: context)
        guard phrases != lastBiasPhrases else { return }
        lastBiasPhrases = phrases
        let rejected = await Task.detached(priority: .userInitiated) { biasEngine.setBiasPhrases(phrases) }.value
        vocabulary.rejected = rejected
        vocabulary.activeCount = phrases.count - rejected.count
    }
}
