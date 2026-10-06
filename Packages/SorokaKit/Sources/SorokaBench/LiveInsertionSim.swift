import Foundation
import SorokaCore
import SorokaText

/// Simulated text field for perf-dictation: caret at the end, insertion costs modeled after `TextInserter`.
/// `ax`: Accessibility (each call `axMs`, read-back replacement supported); `pasteboard`: ⌘V (`pasteMs` until the
/// text is in, then the clipboard restore keeps the inserter busy for `restoreMs`; no in-place replacement).
struct SimulatedField {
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
    var preceding: String? { String(text.suffix(64)) }

    /// Returns when the text is in the field; the caller stays busy until `busyUntil`.
    mutating func insert(_ string: String) async -> (landed: Timestamp, method: Int) {
        calls += 1
        switch target {
        case .ax:
            try? await Task.sleep(for: .milliseconds(axMs))
            text += string
            return (.now(), 0)
        case .pasteboard:
            try? await Task.sleep(for: .milliseconds(pasteMs))
            text += string
            let landed = Timestamp.now()
            try? await Task.sleep(for: .milliseconds(restoreMs))
            return (landed, 1)
        }
    }

    /// Selects `old` right before the caret and replaces it (AX only).
    mutating func replaceBeforeCaret(_ old: String, with new: String) async -> Bool {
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
