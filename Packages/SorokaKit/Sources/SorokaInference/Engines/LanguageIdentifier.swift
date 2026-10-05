import Foundation
import SorokaCore
import SorokaMetrics

/// Spoken language ID, Russian vs English, without a dedicated model: both installed recognizers decode the same
/// audio — GigaAM e2e_rnnt (Russian only, Cyrillic output) and Parakeet Unified (English only) — and a logistic
/// model over their decode confidence (`DecodeStats`) decides. A recognizer fed the other language is less sure of
/// the tokens it emits. Russian with English terms stays Russian (GigaAM transliterates the terms confidently).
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

    let ru: GigaAMRNNTEngine?
    let en: ParakeetEngine?

    /// Either engine may be missing; then the other language can't be recognized anyway and the decision is fixed.
    public init(ru: GigaAMRNNTEngine?, en: ParakeetEngine?) {
        self.ru = ru
        self.en = en
    }

    /// Decision plus both recognizers' text of the same clip (a caller can keep the chosen one: no second pass).
    public struct Analysis: Sendable {
        public var decision: Decision
        public var ruText: String
        public var enText: String

        public func text(for language: Language) -> String { language == .ru ? ruText : enText }
    }

    /// True when both recognizers are installed (otherwise every decision is the one installed language).
    public var canDecide: Bool { ru != nil && en != nil }

    /// Decides on ≤ 30 s of 16 kHz audio (1–2 s of speech is enough, see `Bench/scripts/lid_eval.py`).
    public func identify(_ samples: [Float]) async throws -> Decision {
        try await analyze(samples).decision
    }

    /// Runs both recognizers on the first ≤ 30 s of `samples` concurrently and decides.
    public func analyze(_ samples: [Float]) async throws -> Analysis {
        let clip = Array(samples.prefix(30 * 16_000))
        let seconds = Double(clip.count) / 16_000
        guard let ru, let en else {
            let language: Language = self.ru == nil ? .en : .ru
            return Analysis(decision: Decision(language: language, probabilityRU: language == .ru ? 1 : 0, seconds: seconds),
                            ruText: "", enText: "")
        }
        let start = Timestamp.now()
        async let r = ru.transcribeWithStats(clip)
        async let e = en.transcribeWithStats(clip)
        let ruResult = try await r, enResult = try await e
        let p = Self.probabilityRU(ru: ruResult?.stats, en: enResult.stats)
        PerfRecorder.shared.record("lid.identify_ms", start.milliseconds(to: .now()))
        return Analysis(decision: Decision(language: p >= 0.5 ? .ru : .en, probabilityRU: p, seconds: seconds),
                        ruText: ruResult?.text ?? "", enText: enResult.text.trimmingCharacters(in: .whitespaces))
    }

    /// Logistic model over both decoders' confidence (fitted by `Bench/scripts/lid_eval.py`).
    public static func probabilityRU(ru: DecodeStats?, en: DecodeStats?) -> Double {
        let x = features(ru: ru, en: en)
        var z = weights.bias
        for (w, v) in zip(weights.w, x) { z += w * v }
        return 1 / (1 + exp(-z))
    }

    /// Feature vector: per recognizer mean log-probability of emitted tokens, mean max-softmax per step, blank
    /// probability, entropy and share of unsure emissions.
    static func features(ru: DecodeStats?, en: DecodeStats?) -> [Double] {
        func f(_ s: DecodeStats?) -> [Double] {
            guard let s, s.steps > 0 else { return [-3, 0.5, 1, 1, 1] }
            return [s.emitted > 0 ? s.meanEmitLogProb : -3, s.meanMaxProb, s.meanBlankProb, s.meanEntropy,
                    s.emitted > 0 ? s.unsureFraction : 1]
        }
        return f(ru) + f(en)
    }

    static let weights: (bias: Double, w: [Double]) = (0, [4, 0, 0, 0, 0, -4, 0, 0, 0, 0])
}
