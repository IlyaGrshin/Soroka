import Foundation
import SorokaCore
import SorokaMetrics

/// Spoken language ID, Russian vs English, without a dedicated model: the installed recognizers decode the audio —
/// GigaAM e2e_rnnt (Russian only, Cyrillic output) and Parakeet Unified (English only) — and logistic models over their
/// decode confidence (`DecodeStats`: token log-probability, max-softmax, blank probability, entropy, token rate,
/// characters per second) decide. A recognizer fed the other language is less sure of its tokens and emits them at
/// an unusual rate. Cascade: GigaAM alone (~10–20 ms) decides when it is sure (`cascadeConfidence`, about half the
/// clips), otherwise Parakeet runs too (~60–80 ms) and the two-recognizer model decides.
/// `Bench/scripts/lid_eval.py` (5-fold CV, FLEURS/Golos/LibriSpeech + Russian with English terms): 98.0 % at 1 s of
/// speech, 99.7 % at 2 s.
public final class LanguageIdentifier: Sendable {
    public struct Decision: Sendable, Equatable {
        public var language: Language
        /// Posterior of Russian, 0…1.
        public var probabilityRU: Double
        /// Audio seconds the decision is based on.
        public var seconds: Double

        public init(language: Language, probabilityRU: Double, seconds: Double) {
            self.language = language
            self.probabilityRU = probabilityRU
            self.seconds = seconds
        }

        /// Log-odds of Russian (positive = Russian).
        public var logOdds: Double { log(max(probabilityRU, 1e-9) / max(1 - probabilityRU, 1e-9)) }
        /// Posterior of the chosen language.
        public var confidence: Double { max(probabilityRU, 1 - probabilityRU) }
    }

    /// Decision plus the text each recognizer that ran produced for the same clip (a caller keeps the chosen one:
    /// no second pass). `enText` is nil when the cascade stopped after GigaAM.
    public struct Analysis: Sendable {
        public var decision: Decision
        public var ruText: String?
        public var enText: String?

        public func text(for language: Language) -> String? { language == .ru ? ruText : enText }
    }

    let ru: GigaAMRNNTEngine?
    let en: ParakeetEngine?
    /// GigaAM-only posterior at or above which Parakeet is skipped.
    public let cascadeConfidence: Double

    /// Either engine may be missing; then the other language can't be recognized anyway and the decision is fixed.
    public init(ru: GigaAMRNNTEngine?, en: ParakeetEngine?, cascadeConfidence: Double = 0.95) {
        self.ru = ru
        self.en = en
        self.cascadeConfidence = cascadeConfidence
    }

    /// True when both recognizers are installed (otherwise every decision is the one installed language).
    public var canDecide: Bool { ru != nil && en != nil }

    /// Decides on ≤ 30 s of 16 kHz audio (1–2 s of speech is enough).
    public func identify(_ samples: [Float]) async throws -> Decision {
        try await analyze(samples).decision
    }

    /// Decides on the first ≤ 30 s of `samples`. `needText`: also run Parakeet when the cascade decided English
    /// from GigaAM alone, so the English text is there.
    public func analyze(_ samples: [Float], needText: Bool = false) async throws -> Analysis {
        let clip = Array(samples.prefix(30 * 16_000))
        let seconds = Double(clip.count) / 16_000
        guard let ru, let en else {
            let language: Language = self.ru == nil ? .en : .ru
            return Analysis(decision: Decision(language: language, probabilityRU: language == .ru ? 1 : 0, seconds: seconds),
                            ruText: nil, enText: nil)
        }
        let start = Timestamp.now()
        let ruResult = try await ru.transcribeWithStats(clip)
        let ruText = ruResult?.text ?? ""
        let pRU = Self.probabilityRU(ru: ruResult?.stats, ruChars: ruText.count, seconds: seconds)
        if max(pRU, 1 - pRU) >= cascadeConfidence {
            PerfRecorder.shared.record("lid.identify_ms", start.milliseconds(to: .now()))
            PerfRecorder.shared.record("lid.cascade_short", 1)
            let decision = Decision(language: pRU >= 0.5 ? .ru : .en, probabilityRU: pRU, seconds: seconds)
            let enText = decision.language == .en && needText ? try await en.transcribe(clip, language: .en).text : nil
            return Analysis(decision: decision, ruText: ruText, enText: enText)
        }
        let enResult = try await en.transcribeWithStats(clip)
        let enText = enResult.text.trimmingCharacters(in: .whitespaces)
        let p = Self.probabilityRU(ru: ruResult?.stats, ruChars: ruText.count, en: enResult.stats, enChars: enText.count,
                                   seconds: seconds)
        PerfRecorder.shared.record("lid.identify_ms", start.milliseconds(to: .now()))
        return Analysis(decision: Decision(language: p >= 0.5 ? .ru : .en, probabilityRU: p, seconds: seconds),
                        ruText: ruText, enText: enText)
    }

    /// Both recognizers' statistics (two-recognizer model).
    public static func probabilityRU(ru: DecodeStats?, ruChars: Int, en: DecodeStats?, enChars: Int, seconds: Double) -> Double {
        logistic(both, features(ru, chars: ruChars, seconds: seconds) + features(en, chars: enChars, seconds: seconds))
    }

    /// GigaAM's statistics alone (first stage of the cascade).
    public static func probabilityRU(ru: DecodeStats?, ruChars: Int, seconds: Double) -> Double {
        logistic(gigaAMOnly, features(ru, chars: ruChars, seconds: seconds))
    }

    /// Per recognizer: mean log-probability of emitted tokens, mean max-softmax per step, mean blank probability,
    /// mean entropy, share of emissions below p = 0.5, tokens per encoder frame, text characters per second.
    static func features(_ s: DecodeStats?, chars: Int, seconds: Double) -> [Double] {
        guard let s, s.steps > 0 else { return [-3, 0.5, 1, 1, 1, 0, 0] }
        return [s.emitted > 0 ? s.meanEmitLogProb : -3, s.meanMaxProb, s.meanBlankProb, s.meanEntropy,
                s.emitted > 0 ? s.unsureFraction : 1, Double(s.emitted) / Double(max(1, s.frames)),
                Double(chars) / max(seconds, 0.1)]
    }

    static func logistic(_ model: (bias: Double, w: [Double]), _ x: [Double]) -> Double {
        var z = model.bias
        for (w, v) in zip(model.w, x) { z += w * v }
        return 1 / (1 + exp(-z))
    }

    /// `lid_eval.py` "Final weights", fitted on 4.5k clips (0.5–3 s of speech) of 9 sets.
    static let both: (bias: Double, w: [Double]) = (-1.5513, [
        0.4125, 1.2113, 3.8071, -6.3249, -1.6644, -9.1581, 0.3444,     // GigaAM
        -0.9206, -1.6326, -0.6731, 5.7323, 0.0917, 3.3498, -0.2334,    // Parakeet
    ])
    static let gigaAMOnly: (bias: Double, w: [Double]) = (-3.7905, [0.7053, 1.0397, 5.7959, -6.3463, -2.3732, -14.6321, 0.4557])
}
