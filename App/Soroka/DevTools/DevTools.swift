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
    private var timeline = DictationWordTimeline()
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
            if sessions.isEmpty { sessions = Array(journal.load(days: 2).reversed().prefix(Self.maxSessions)) }
        } else {
            resources.stop()
        }
    }

    // MARK: - Dictation hooks (AppModel)

    /// Fn down: before the pipeline starts (the probe must be recording when the microphone starts).
    func dictationBegan(fnDown: Timestamp) {
        guard enabled else { return }
        DevProbe.beginSession()
        DevProbe.mark(.fnDown, at: fnDown)
        timeline = DictationWordTimeline()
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
        let now = Timestamp.now()
        if case .partial(let partial) = event, !partial.isEmpty {
            let stable = partial.stable.split(whereSeparator: \.isWhitespace).count
            let volatile = partial.volatile.split(whereSeparator: \.isWhitespace).count
            DevProbe.mark(.partialShown, at: now, a: stable, b: volatile, c: partial.text.count)
        }
        timeline.apply(event, at: now)
    }

    func insertionStarted(_ index: Int) {
        DevProbe.mark(.insertStart, a: index)
    }

    /// `method`: 0 Accessibility, 1 pasteboard, 2 in-app (onboarding), 3 nothing left (live insertion put it all in).
    func insertionEnded(_ index: Int, method: Int, at time: Timestamp) {
        guard DevProbe.isRecording else { return }
        DevProbe.mark(.insertEnd, at: time, a: index, b: method)
        timeline.inserted(segment: index, at: time)
    }

    /// Live insertion: a chunk of stable words of segment `index` goes in; `words` = the segment's words in the field after it.
    func chunkStarted(_ index: Int) {
        DevProbe.mark(.chunkInsertStart, a: index)
    }

    func chunkEnded(_ index: Int, words: Int, method: Int, at time: Timestamp) {
        guard DevProbe.isRecording else { return }
        DevProbe.mark(.chunkInsertEnd, at: time, a: index, b: method, c: words)
        timeline.inserted(segment: index, words: words, at: time)
    }

    /// A segment's final text did not continue its live chunks; `corrected`: replaced in place (AX read-back).
    func liveDivergence(_ index: Int, corrected: Bool) {
        DevProbe.mark(.liveDivergence, a: index, b: corrected ? 1 : 0)
    }

    /// After the last insertion: saves this launch's metrics snapshot (`PerfSnapshotSharing`, tools on or off), then
    /// builds the waterfall (word alignment runs at utility priority off the main thread), appends the journal line
    /// and, if enabled, saves audio + text for the bench.
    func dictationFinished(pipeline: DictationPipeline, engine: (any ASREngine)?, result: DictationResult?,
                           insertedText: String, labels: [String: String]) {
        PerfSnapshotSharing.persist()
        guard enabled, let log = DevProbe.endSession() else { return }
        let timeline = timeline
        let startedAt = startedAt
        let fieldBefore = fieldBefore
        self.fieldBefore = nil
        let fieldAfter = captureEnabled ? fieldBefore?.field.value : nil
        let capture = captureEnabled
        var labels = labels
        labels["thermal"] = ProcessInfo.processInfo.thermalState.name
        labels["power"] = ProcessSampler.powerSource()
        labels["app_version"] = AppInfo.shortVersion ?? "dev"
        let load = resources.summary(since: startedAt)
        Task {
            let audio = await pipeline.recordedAudio()
            let rnnt = engine as? GigaAMRNNTEngine
            // Word end times: offline RNN-T pass per segment (same audio the segments were cut from), after the
            // insertion and at low priority so it never competes with the next dictation's first segment.
            let words = await Task.detached(priority: .utility) { () -> (visible: [Double], inserted: [Double]) in
                guard let rnnt, let origin = log.audioOrigin else { return ([], []) }
                var alignment: [(word: String, end: Double)] = []
                for cut in log.all(.segmentCut) {
                    let range = Int(cut.value)..<min(Int(cut.value2), audio.count)
                    guard !range.isEmpty else { continue }
                    let words = (try? await rnnt.alignWords(Array(audio[range]), offsetSamples: range.lowerBound)) ?? []
                    alignment += words.map { ($0.text, $0.end) }
                }
                return timeline.latencies(alignment: alignment, origin: origin)
            }.value
            var record = DictationWaterfall.build(log, words: words, labels: labels, date: startedAt)
            for (key, value) in load { record.metrics[key] = value }
            if let result {
                record.metrics["speculative_hit"] = result.speculativeHit ? 1 : 0
                record.metrics["partial_updates"] = Double(timeline.partialUpdates)
                record.metrics["partial_rewrites"] = Double(timeline.rewrites)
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

#else
import SorokaCore
import SorokaInference
import SorokaInput
import SorokaPipelines

// periphery:ignore - Release stub: its members and parameters are unused by design
/// Release: the dictation hooks of the developer tools do nothing, so `AppModel` calls them without `#if DEBUG`.
/// The inserted text and the journal labels are autoclosures: Release never builds them.
@MainActor
final class DevTools {
    static let shared = DevTools()
    let captureEnabled = false

    private init() {}

    func dictationBegan(fnDown: Timestamp) {}
    func snapshotField(_ inserter: TextInserter) {}
    func fnReleased(at time: Timestamp) {}
    func shown(_ event: DictationEvent) {}
    func insertionStarted(_ index: Int) {}
    func insertionEnded(_ index: Int, method: Int, at time: Timestamp) {}
    func chunkStarted(_ index: Int) {}
    func chunkEnded(_ index: Int, words: Int, method: Int, at time: Timestamp) {}
    func liveDivergence(_ index: Int, corrected: Bool) {}
    func dictationFinished(pipeline: DictationPipeline, engine: (any ASREngine)?, result: DictationResult?,
                           insertedText: @autoclosure () -> String, labels: @autoclosure () -> [String: String]) {}
    func dictationCancelled() {}
}
#endif
