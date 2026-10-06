import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaText

/// Post-call pass for the app channel: diarize first, then recognize each speaker turn separately, so a
/// segment never spans a change of speaker (live VAD segmentation can, when people talk without pauses).
public enum CallFinalPass {
    /// Diarizer input: the app channel lifted by `VADInputNormalizer` (same AGC as the live VAD), so quiet remote
    /// speakers get speaker turns; recognition still runs on the original audio.
    public static func diarizationInput(_ audio: [Float]) -> [Float] {
        VADInputNormalizer.normalized(audio)
    }

    /// Nemotron 3 Diarization over the whole channel (offline asset: 30 s chunks, ≈ 1000× real time on the ANE) →
    /// non-overlapping turns (each 10 ms frame goes to its most probable active speaker; same-speaker gaps < `bridge`
    /// are bridged), so overlapped speech is recognized once. Bridge 1.0 s (the `speakers.offline` route): Nemotron marks
    /// speech word-tight, so 0.5 s left 4.6 % of YT-RU speech missed (DER 10.7 → 10.1, confusion unchanged; plan.md
    /// «Постобработка Nemotron»).
    public static func diarize(_ audio: [Float], nemotron: NemotronDiarizer, bridge: Double = 1.0) async throws -> [SpeakerTurn] {
        let stream = try nemotron.makeStream()
        _ = try await stream.feed(diarizationInput(audio))
        _ = try await stream.finish()
        return NemotronDiarizer.exclusiveTurns(stream.activity, bridge: bridge)
    }

    /// Same-speaker turns separated by ≤ `gap` seconds merged.
    static func merge(_ turns: [SpeakerTurn], gap: Double) -> [SpeakerTurn] {
        var merged: [SpeakerTurn] = []
        for t in turns.sorted(by: { $0.start < $1.start }) {
            if var last = merged.last, last.speaker == t.speaker, t.start - last.end <= gap {
                last.end = max(last.end, t.end)
                merged[merged.count - 1] = last
            } else {
                merged.append(t)
            }
        }
        return merged
    }

    /// Merges same-speaker turns separated by short gaps, then transcribes each merged turn.
    public static func transcribeByTurns(_ audio: [Float], turns: [SpeakerTurn], engine: any ASREngine,
                                         language: Language?, mergeGap: Double = 0.5) async throws -> [TranscriptSegment] {
        var order: [Int: Int] = [:]
        var out: [TranscriptSegment] = []
        for t in merge(turns, gap: mergeGap) {
            let from = max(0, Int(t.start * 16_000)), to = min(audio.count, Int(t.end * 16_000))
            guard to - from >= 4_800 else { continue } // < 0.3 s: not worth a pass
            let text = try await engine.transcribe(Array(audio[from..<to]), language: language).text
                .trimmingCharacters(in: .whitespaces)
            guard !text.isEmpty else { continue }
            let index = order[t.speaker] ?? { order[t.speaker] = order.count; return order.count - 1 }()
            out.append(TranscriptSegment(speaker: .remote(index), start: t.start, end: t.end,
                                         text: FillerRemover.russian.apply(text)))
        }
        return out
    }

    /// Per-speaker language: each merged turn's first `lidWindow` seconds are decoded by both recognizers
    /// (`LanguageIdentifier`); a speaker's language is the evidence of their first `speakerSeconds` of turns; it decides
    /// turns whose own decision is unsure (< `turnOverride`, or < 1 s) — a sure turn keeps its language, since the
    /// diarizer can merge two speakers (seen: a Russian and an English voice in one cluster). Russian turns go to
    /// GigaAM, English ones to Parakeet Unified (a turn within the window reuses that text; a longer one is recognized whole by the chosen
    /// engine). `pad`: seconds added around each turn (word-tight diarizer boundaries), never past the middle of the
    /// gap to a neighbouring turn.
    public static func transcribeByTurns(_ audio: [Float], turns: [SpeakerTurn], recognizers: CallRecognizers,
                                         mergeGap: Double = 0.5, pad: Double = 0.15, lidWindow: Double = 30,
                                         speakerSeconds: Double = 20, turnOverride: Double = 0.9) async throws -> [TranscriptSegment] {
        var stats = Stats()
        return try await transcribeByTurns(audio, turns: turns, recognizers: recognizers, mergeGap: mergeGap, pad: pad,
                                           lidWindow: lidWindow, speakerSeconds: speakerSeconds, turnOverride: turnOverride,
                                           stats: &stats)
    }

    /// Stage timings of `transcribeByTurns` (developer tools): language ID over the turns, recognition per language
    /// (a turn inside the LID window reuses its LID text, so its time is in `lidMs`), turns per language.
    public struct Stats: Sendable {
        public var lidMs = 0.0
        public var asrMs: [String: Double] = [:]
        public var turns: [String: Int] = [:]
        public init() {}
    }

    /// Where `transcribeByTurns` is (for a progress UI): the language-ID pass over the turns, then recognition.
    /// Audio seconds count the turns' spans (what is actually decoded), so `fraction` tracks the work, not the call.
    public struct Progress: Sendable, Equatable {
        public enum Stage: Sendable, Equatable {
            case identifying
            case recognizing(Language?)
        }
        public var stage: Stage
        public var turnsDone: Int
        public var turnsTotal: Int
        public var audioDone: Double
        public var audioTotal: Double
        /// Of both passes (language ID decodes ≤ `lidWindow` of each turn with both recognizers).
        public var fraction: Double

        public init(stage: Stage, turnsDone: Int, turnsTotal: Int, audioDone: Double, audioTotal: Double, fraction: Double) {
            self.stage = stage
            self.turnsDone = turnsDone
            self.turnsTotal = turnsTotal
            self.audioDone = audioDone
            self.audioTotal = audioTotal
            self.fraction = fraction
        }
    }

    public static func transcribeByTurns(_ audio: [Float], turns: [SpeakerTurn], recognizers: CallRecognizers,
                                         mergeGap: Double = 0.5, pad: Double = 0.15, lidWindow: Double = 30,
                                         speakerSeconds: Double = 20, turnOverride: Double = 0.9,
                                         stats: inout Stats,
                                         progress: (@Sendable (Progress) -> Void)? = nil) async throws -> [TranscriptSegment] {
        let merged = merge(turns, gap: mergeGap)
        var spans: [(turn: SpeakerTurn, from: Int, to: Int)] = []
        for (i, t) in merged.enumerated() {
            let before = i > 0 ? (merged[i - 1].end + t.start) / 2 : 0
            let after = i + 1 < merged.count ? (t.end + merged[i + 1].start) / 2 : Double(audio.count) / 16_000
            let start = max(t.start - pad, min(before, t.start)), end = min(t.end + pad, max(after, t.end))
            let from = max(0, Int(start * 16_000)), to = min(audio.count, Int(end * 16_000))
            if to - from >= 4_800 { spans.append((t, from, to)) } // < 0.3 s: not worth a pass
        }
        let window = Int(lidWindow * 16_000)
        // Work units: LID decodes each turn's first window twice (both recognizers); recognition decodes a turn once
        // unless it fits the window (then the LID text is reused).
        let canDecide = recognizers.identifier.canDecide
        let lidSamples = canDecide ? spans.reduce(0) { $0 + 2 * min($1.to - $1.from, window) } : 0
        let asrSamples = spans.reduce(0) { $0 + (canDecide && $1.to - $1.from <= window ? 0 : $1.to - $1.from) }
        let audioTotal = Double(spans.reduce(0) { $0 + $1.to - $1.from }) / 16_000
        var work = 0
        func report(_ stage: Progress.Stage, _ done: Int, _ audioDone: Int) {
            guard let progress else { return }
            let total = lidSamples + asrSamples
            progress(Progress(stage: stage, turnsDone: done, turnsTotal: spans.count, audioDone: Double(audioDone) / 16_000,
                              audioTotal: audioTotal, fraction: total > 0 ? min(1, Double(work) / Double(total)) : 1))
        }
        var analyses: [LanguageIdentifier.Analysis?] = Array(repeating: nil, count: spans.count)
        var evidence: [Int: LanguageEvidence] = [:]
        let lidStarted = Timestamp.now()
        if canDecide {
            var audioDone = 0
            report(.identifying, 0, 0)
            for (i, s) in spans.enumerated() {
                let clip = Array(audio[s.from..<min(s.to, s.from + window)])
                let analysis = try await recognizers.identifier.analyze(clip)
                analyses[i] = analysis
                var e = evidence[s.turn.speaker] ?? LanguageEvidence()
                if e.seconds < speakerSeconds, analysis.decision.seconds >= 1 { e.add(analysis.decision) }
                evidence[s.turn.speaker] = e
                work += 2 * clip.count
                audioDone += s.to - s.from
                report(.identifying, i + 1, audioDone)
            }
            stats.lidMs += lidStarted.milliseconds(to: .now())
        }
        var order: [Int: Int] = [:]
        var out: [TranscriptSegment] = []
        var recognized = 0
        if !spans.isEmpty { report(.recognizing(nil), 0, 0) }
        for (i, s) in spans.enumerated() {
            var text = ""
            var language: Language?
            let started = Timestamp.now()
            if let analysis = analyses[i] {
                let chosen = (evidence[s.turn.speaker] ?? LanguageEvidence()).choose(analysis.decision, override: turnOverride,
                                                                                     minSeconds: 1)
                language = chosen
                if s.to - s.from <= window, let known = analysis.text(for: chosen) {
                    text = known
                } else {
                    text = try await recognizers.engine(for: chosen)?.transcribe(Array(audio[s.from..<s.to]), language: chosen).text ?? ""
                }
            } else if let engine = recognizers.engine(for: nil) {
                language = recognizers.ru != nil ? .ru : recognizers.en != nil ? .en : nil
                text = try await engine.transcribe(Array(audio[s.from..<s.to]), language: language).text
            }
            if !(canDecide && s.to - s.from <= window) { work += s.to - s.from }
            recognized += s.to - s.from
            report(.recognizing(language), i + 1, recognized)
            let key = language?.rawValue ?? "none"
            stats.asrMs[key, default: 0] += started.milliseconds(to: .now())
            stats.turns[key, default: 0] += 1
            text = text.trimmingCharacters(in: .whitespaces)
            guard !text.isEmpty else { continue }
            let index = order[s.turn.speaker] ?? { order[s.turn.speaker] = order.count; return order.count - 1 }()
            out.append(TranscriptSegment(speaker: .remote(index), start: s.turn.start, end: s.turn.end,
                                         text: (language == .en ? FillerRemover.english : FillerRemover.russian).apply(text),
                                         language: language))
        }
        return out
    }
}
