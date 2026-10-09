import Foundation
import SorokaCore
import Synchronization

/// Accumulated language evidence of one speaker or channel: clipped log-odds of Russian from successive decisions.
public struct LanguageEvidence: Sendable, Equatable {
    public private(set) var logOdds = 0.0
    /// Audio seconds of the decisions added.
    public private(set) var seconds = 0.0
    /// A single decision moves the evidence by at most this much (one odd clip can't outvote a speaker's history).
    public var clip = 6.0

    public init() {}

    public mutating func add(_ decision: LanguageIdentifier.Decision) {
        logOdds += min(max(decision.logOdds, -clip), clip)
        seconds += decision.seconds
    }

    /// Language so far; nil without evidence.
    public var language: Language? { seconds == 0 || logOdds == 0 ? nil : logOdds > 0 ? .ru : .en }

    /// Language of one segment/turn: the speaker's language, unless the segment's own decision is confident
    /// (≥ `override` posterior on ≥ `minSeconds` of audio) for the other language — someone switching languages.
    public func choose(_ decision: LanguageIdentifier.Decision, override: Double = 0.99, minSeconds: Double = 1.5) -> Language {
        guard let prior = language else { return decision.language }
        if decision.language != prior, decision.confidence >= override, decision.seconds >= minSeconds { return decision.language }
        return prior
    }
}

/// Per-language recognizers of a call: GigaAM e2e_rnnt for Russian, Parakeet Unified for English; `fallback`
/// (Parakeet Ultra, else the dictation engine) only when neither is installed.
public struct CallRecognizers: Sendable {
    public let ru: GigaAMRNNTEngine?
    public let en: ParakeetEngine?
    public let fallback: (any ASREngine)?
    public let identifier: LanguageIdentifier

    public init(ru: GigaAMRNNTEngine?, en: ParakeetEngine?, fallback: (any ASREngine)? = nil) {
        self.ru = ru
        self.en = en
        self.fallback = fallback
        identifier = LanguageIdentifier(ru: ru, en: en)
    }

    /// Engine for `language`; the other installed one (or the fallback) when it is missing.
    public func engine(for language: Language?) -> (any ASREngine)? {
        switch language {
        case .ru: ru ?? fallback ?? en
        case .en: en ?? fallback ?? ru
        case nil: ru ?? en ?? fallback
        }
    }

    public var isEmpty: Bool { ru == nil && en == nil && fallback == nil }

    /// "gigaam_v3_e2e_rnnt+parakeet_unified_en" style key for stored transcripts.
    public var variantKey: String {
        let keys = [ru?.descriptor.variantKey, en?.descriptor.variantKey].compactMap { $0 }
        return keys.isEmpty ? fallback?.descriptor.variantKey ?? "none" : keys.joined(separator: "+")
    }

    public func prepare() async throws {
        try await ru?.prepare()
        try await en?.prepare()
        if ru == nil, en == nil { try await fallback?.prepare() }
    }

    /// Recognizes `samples` in the language chosen by `evidence` + this clip's own decision (both recognizers decode
    /// the first `window` seconds; a clip within the window reuses the chosen recognizer's text). Without both
    /// recognizers, just transcribes with the one installed.
    /// - Returns: text, the language used and the clip's decision (nil when no decision was made).
    public func transcribe(_ samples: [Float], evidence: LanguageEvidence, window: Double = 30, override: Double = 0.99)
        async throws -> (text: String, language: Language?, decision: LanguageIdentifier.Decision?) {
        guard identifier.canDecide else {
            guard let engine = engine(for: nil) else { return ("", nil, nil) }
            let language: Language? = ru != nil ? .ru : en != nil ? .en : nil
            return (try await engine.transcribe(samples, language: language).text, language, nil)
        }
        let limit = Int(window * 16_000)
        let analysis = try await identifier.analyze(Array(samples.prefix(limit)))
        let language = evidence.choose(analysis.decision, override: override, minSeconds: 1)
        if samples.count <= limit, let text = analysis.text(for: language) { return (text, language, analysis.decision) }
        let text = try await engine(for: language)?.transcribe(samples, language: language).text ?? ""
        return (text, language, analysis.decision)
    }
}

/// `ASREngine` that picks the language per segment for one channel (`CallTranscriber`): every segment is decoded by
/// both recognizers (cascade); a segment follows its own decision when it is fairly sure (≥ 0.9), else the channel's
/// accumulated evidence (a channel can carry several speakers and languages).
public final class LanguageRoutedEngine: ASREngine, Sendable {
    public let recognizers: CallRecognizers
    private let evidence = Mutex(LanguageEvidence())

    public init(_ recognizers: CallRecognizers) {
        self.recognizers = recognizers
    }

    public var descriptor: EngineDescriptor {
        let parts = [recognizers.ru?.descriptor, recognizers.en?.descriptor].compactMap { $0 }
        guard !parts.isEmpty else {
            return recognizers.fallback?.descriptor
                ?? EngineDescriptor(id: "none", languages: [], backend: .coreML, quantization: "none", sizeBytes: 0, streaming: false)
        }
        return EngineDescriptor(id: parts.map(\.id).joined(separator: "+"), languages: Set(parts.flatMap(\.languages)),
                                backend: .coreML, quantization: parts.map(\.quantization).joined(separator: "+"),
                                sizeBytes: parts.map(\.sizeBytes).reduce(0, +), streaming: false)
    }

    /// The channel's language so far (nil before the first decision).
    public var language: Language? { evidence.withLock { $0.language } }

    public func prepare() async throws { try await recognizers.prepare() }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        let duration = Double(samples.count) / 16_000
        if let language, let engine = recognizers.engine(for: language) {
            var t = try await engine.transcribe(samples, language: language)
            t.language = language
            return t
        }
        let prior = evidence.withLock { $0 }
        // A channel can carry several speakers and languages: a segment follows its own decision unless unsure.
        let result = try await recognizers.transcribe(samples, evidence: prior, override: 0.9)
        // Very short clips (< 1 s) say little about the channel's language.
        if let decision = result.decision, decision.seconds >= 1 { evidence.withLock { $0.add(decision) } }
        return Transcription(text: result.text, language: result.language, audioDuration: duration)
    }
}
