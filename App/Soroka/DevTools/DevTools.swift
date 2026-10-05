#if DEBUG
import AppKit
import Foundation
import Observation
import SorokaCore
import SorokaInference
import SorokaInput
import SorokaMetrics
import SorokaPipelines

/// Developer tools (Debug builds only; off by default; Settings → Диагностика → Инструменты разработчика):
/// a waterfall of every dictation, a resource panel, a metrics-only journal and optional audio/text capture for the
/// bench. Everything stays in `~/Library/Application Support/Soroka-Dev`; nothing is logged to os_log.
@MainActor @Observable
final class DevTools {
    static let shared = DevTools()

    enum Key {
        static let enabled = "devToolsEnabled"
        static let capture = "devCaptureEnabled"
    }

    nonisolated static let root = URL.applicationSupportDirectory.appending(path: "Soroka-Dev", directoryHint: .isDirectory)

    var enabled: Bool {
        didSet {
            UserDefaults.standard.set(enabled, forKey: Key.enabled)
            apply()
        }
    }
    /// Save the audio, the recognized/inserted text and the user's corrections of each dictation (dataset for the bench).
    var captureEnabled: Bool {
        didSet { UserDefaults.standard.set(captureEnabled, forKey: Key.capture) }
    }

    /// Most recent sessions first (this launch + today's journal).
    private(set) var sessions: [DevSessionRecord] = []
    static let maxSessions = 100
    let resources = DevResourceMonitor()
    let journal = DevJournal(directory: root.appending(path: "journal", directoryHint: .isDirectory))
    let capture = DevCapture(root: root.appending(path: "dataset", directoryHint: .isDirectory))

    /// The dictation being recorded (between Fn down and the session's finish).
    private var recorder = DictationDevRecorder()
    private var startedAt = Date()
    private var fieldBefore: (field: FocusedField, value: String)?

    private init() {
        enabled = UserDefaults.standard.bool(forKey: Key.enabled)
        captureEnabled = UserDefaults.standard.bool(forKey: Key.capture)
        apply()
    }

    private func apply() {
        DevProbe.setEnabled(enabled)
        if enabled {
            resources.start()
            if sessions.isEmpty { loadJournal() }
        } else {
            resources.stop()
        }
    }

    /// Today's and yesterday's sessions from the journal, read off the main thread; sessions recorded meanwhile stay first.
    private func loadJournal() {
        let journal = journal
        Task {
            let loaded = await Task.detached(priority: .utility) { journal.load(days: 2).filter { $0.kind == "dictation" } }.value
            let known = Set(sessions.map(\.id))
            sessions = Array((sessions + loaded.reversed().filter { !known.contains($0.id) }).prefix(Self.maxSessions))
        }
    }

    // MARK: - Dictation hooks (AppModel)

    /// Fn down: before the pipeline starts (the probe must be recording when the microphone starts).
    func dictationBegan(fnDown: Timestamp) {
        guard enabled else { return }
        DevProbe.beginSession()
        DevProbe.mark(.fnDown, at: fnDown)
        recorder = DictationDevRecorder()
        startedAt = Date()
        fieldBefore = nil
    }

    /// After the microphone started (off the critical path): the field's text before anything is inserted.
    func snapshotField(_ inserter: TextInserter) {
        guard enabled, captureEnabled, DevProbe.isRecording else { return }
        capture.flushReadbacks()
        if let field = inserter.focusedField(), let value = field.value { fieldBefore = (field, value) }
    }

    func fnReleased(at time: Timestamp) {
        DevProbe.mark(.fnUp, at: time)
    }

    /// Every pipeline event as the overlay/HUD shows it.
    func shown(_ event: DictationEvent) {
        guard DevProbe.isRecording else { return }
        recorder.shown(event)
    }

    func insertionStarted(_ index: Int) {
        recorder.insertionStarted(index)
    }

    func insertionEnded(_ index: Int, method: DictationDevRecorder.InsertMethod, at time: Timestamp) {
        guard DevProbe.isRecording else { return }
        recorder.insertionEnded(index, method: method, at: time)
    }

    /// After the last insertion: builds the waterfall (word alignment runs at utility priority off the main thread),
    /// appends the journal line and, if enabled, saves audio + text for the bench.
    func dictationFinished(pipeline: DictationPipeline, engine: (any ASREngine)?, result: DictationResult?,
                           insertedText: String, labels: [String: String], inserter: TextInserter) {
        guard enabled, let log = DevProbe.endSession() else { return }
        let recorder = recorder
        let startedAt = startedAt
        let fieldBefore = fieldBefore
        self.fieldBefore = nil
        let fieldAfter = captureEnabled ? fieldBefore?.field.value : nil
        let capture = captureEnabled
        var labels = labels
        labels["thermal"] = ProcessInfo.processInfo.thermalState.name
        labels["power"] = ProcessSampler.powerSource()
        labels["app_version"] = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev"
        let load = resources.summary(since: startedAt)
        Task {
            let audio = await pipeline.recordedAudio()
            let rnnt = engine as? GigaAMRNNTEngine
            // Word end times: offline RNN-T pass per segment (same audio the segments were cut from), after the
            // insertion and at low priority so it never competes with the next dictation's first segment.
            let words = await Task.detached(priority: .utility) {
                await recorder.wordLatencies(log, audio: audio, rnnt: rnnt)
            }.value
            var record = DictationWaterfall.build(log, words: words, labels: labels, date: startedAt)
            for (key, value) in load { record.metrics[key] = value }
            if let result {
                record.metrics["speculative_hit"] = result.speculativeHit ? 1 : 0
                record.metrics["partial_updates"] = Double(recorder.timeline.partialUpdates)
                record.metrics["partial_rewrites"] = Double(recorder.timeline.rewrites)
            }
            self.add(record)
            if capture, let result, !audio.isEmpty {
                self.capture.saveDictation(id: record.id, date: startedAt, audio: audio, recognized: result.text,
                                           inserted: insertedText, language: labels["lang"] ?? "ru",
                                           engine: labels["engine"] ?? "", fieldBefore: fieldBefore?.value,
                                           fieldAfter: fieldAfter, field: fieldBefore?.field)
            }
        }
    }

    /// Fn+key cancel: drop the session.
    func dictationCancelled() {
        _ = DevProbe.endSession()
        fieldBefore = nil
    }

    func add(_ record: DevSessionRecord) {
        sessions.insert(record, at: 0)
        if sessions.count > Self.maxSessions { sessions.removeLast(sessions.count - Self.maxSessions) }
        journal.append(record)
    }

    func clearSessions() { sessions.removeAll() }
}

#endif
