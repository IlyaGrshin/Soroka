import Foundation
import SorokaCore
import SorokaMetrics
import SorokaPipelines
import SorokaText

/// Simulated text field for perf-dictation: caret at the end, insertion costs modeled after `TextInserter`.
/// `ax`: Accessibility (each call `axMs`, read-back replacement supported); `pasteboard`: ⌘V (`pasteMs` until the
/// text is in, then the clipboard restore keeps the inserter busy for `restoreMs`; no in-place replacement).
@MainActor
final class SimulatedField: InsertionField {
    enum Target: String { case ax, pasteboard }

    var text: String
    let target: Target
    var axMs = 8.0
    var pasteMs = 60.0
    var restoreMs = 250.0
    private(set) var calls = 0

    init(text: String, target: Target) {
        self.text = text
        self.target = target
    }

    /// Text left of the caret, as `TextInserter.precedingText` (64 characters).
    func precedingText() -> String? { String(text.suffix(64)) }

    var insertsInApp: Bool { false }

    func frontmost() -> (app: String?, usesPasteboard: Bool) { (nil, target == .pasteboard) }

    /// Returns when the text is in the field; the caller stays busy until the clipboard is restored.
    func insert(_ string: String) async -> InsertionLanding {
        calls += 1
        switch target {
        case .ax:
            try? await Task.sleep(for: .milliseconds(axMs))
            text += string
            return InsertionLanding(method: .accessibility, at: .now())
        case .pasteboard:
            try? await Task.sleep(for: .milliseconds(pasteMs))
            text += string
            let landed = Timestamp.now()
            try? await Task.sleep(for: .milliseconds(restoreMs))
            return InsertionLanding(method: .pasteboard, at: landed)
        }
    }

    /// Selects `old` right before the caret and replaces it (AX only).
    func replaceBeforeCaret(_ old: String, with new: String) async -> Bool {
        guard target == .ax, text.hasSuffix(old) else { return false }
        calls += 1
        try? await Task.sleep(for: .milliseconds(axMs * 2))
        text = String(text.dropLast(old.count)) + new
        return true
    }
}

/// Live-insertion knobs of perf-dictation.
struct LiveInsertionBench {
    var policy: LiveInsertionPolicy
    var target: SimulatedField.Target
    var fieldPrefix: String
    var replacements: ReplacementMap

    init(_ args: Arguments) throws {
        let enabled = args.string("live-insert").map { $0 != "0" } ?? true
        target = SimulatedField.Target(rawValue: args.string("insert-target", default: "ax")) ?? .ax
        var policy = target == .pasteboard ? LiveInsertionPolicy.coarse : LiveInsertionPolicy.fine
        policy.enabled = enabled
        policy.minWords = args.int("live-min-words", default: policy.minWords)
        policy.minInterval = args.double("live-min-interval", default: policy.minInterval)
        policy.holdBack = args.int("live-hold", default: policy.holdBack)
        policy.punctuationHold = args.int("live-punct-hold", default: policy.punctuationHold)
        // --live-conf θ (off: agreement only) --live-conf-rc <s of audio after the word> --live-conf-agree 0|1
        if let v = args.string("live-conf") { policy.confidentWords = v == "off" ? nil : Float(v) }
        policy.confidentRightContext = args.double("live-conf-rc", default: policy.confidentRightContext)
        if let v = args.string("live-conf-agree") { policy.confidentNeedsAgreement = v != "0" }
        self.policy = policy
        fieldPrefix = args.string("field-prefix", default: "")
        replacements = try args.string("replacements").map { ReplacementMap(text: try String(contentsOf: URL(filePath: $0), encoding: .utf8)) }
            ?? ReplacementMap([String: String]())
    }

    var labels: [String: String] {
        ["live_insert": policy.enabled ? "min_words=\(policy.minWords) min_interval=\(policy.minInterval) hold=\(policy.holdBack) punct_hold=\(policy.punctuationHold)"
             + (policy.confidentWords.map { " conf=\($0) conf_rc=\(policy.confidentRightContext) conf_agree=\(policy.confidentNeedsAgreement)" } ?? "") : "off",
         "insert_target": target.rawValue]
    }
}

/// What perf-dictation measures around an insertion session: when words were shown and landed (`WordTiming.Display`),
/// the segments, their commit latencies, and the shadow field that gets plain segment-wise insertion (identity check).
@MainActor
final class BenchInsertionLog {
    private(set) var segments: [DictationSegment] = []
    private(set) var display = WordTiming.Display()
    private(set) var shadow: String
    private let started: Timestamp
    private let replacements: ReplacementMap

    init(started: Timestamp, shadow: String, replacements: ReplacementMap) {
        self.started = started
        self.shadow = shadow
        self.replacements = replacements
    }

    func record(_ progress: InsertionSession.Progress) {
        switch progress {
        case let .event(event, now):
            display.apply(event, at: started.milliseconds(to: now))
            guard case .segment(let segment) = event else { return }
            // Today's behaviour, for the identity check.
            shadow += InsertionFormatter.format(replacements.apply(segment.text), precedingText: String(shadow.suffix(64)))
            PerfRecorder.shared.record("dictation.segment_ready_ms", segment.cutAt.milliseconds(to: now))
            // Commit latency while the key is held: end of speech → final segment text ready.
            if !segment.atRelease {
                PerfRecorder.shared.record("dictation.speech_end_to_segment_ms", segment.speechEndedAt.milliseconds(to: now))
            }
            segments.append(segment)
        case let .chunk(segment, inserted, at):
            display.chunkInserted(segment: segment, words: WordTiming.words(inserted).count, at: started.milliseconds(to: at))
        case let .landed(segment, at):
            display.landed(segment: segment, at: started.milliseconds(to: at))
        }
    }
}
