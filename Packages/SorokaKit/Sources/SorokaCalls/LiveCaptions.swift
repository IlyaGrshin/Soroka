import os
import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

/// Live captions for one channel:
/// - EN: Parakeet Unified buffered streaming (160 ms hops, 560 ms lookahead) — committed words + a volatile tail (the
///   open word and a greedy guess over the lookahead frames, `ParakeetEngine.Stream.push`);
/// - RU: GigaAM e2e_rnnt buffered streaming (`GigaAMRNNTEngine.Stream`) — committed text + a volatile tail;
/// - auto: language ID on the first speech, then the matching stream; re-checked per speaker (`AutoLanguage`);
/// - apple: Apple SpeechTranscriber (system model) — English when the Parakeet pack is not installed.
/// The caller shows the tail of the caption text in the captions panel.
public actor LiveCaptions {
    public enum Source: Sendable {
        case parakeet(ParakeetEngine, ParakeetEngine.StreamingLatency)
        case gigaAM(GigaAMRNNTEngine, hop: Double, vad: any VoiceActivityDetector)
        case auto(AutoLanguage)
        /// System SpeechTranscriber streaming (prepared `SpeechTranscriberEngine`: its system asset is installed).
        case apple(SpeechTranscriberEngine)
    }

    /// Automatic RU/EN captions. Audio is buffered from the first speech frame; once `decisionSpeech` seconds of
    /// speech were heard, `LanguageIdentifier` decides (waiting for up to `maxDecisionSpeech` while unsure), the
    /// stream of that language starts and the buffered audio is replayed into it (no words are lost; the first ones
    /// appear right after the decision). With speaker labels (`addSpeakerLabels`), each new speaker's first
    /// `checkSpeech` seconds of a turn are identified too (until `speakerSeconds` of evidence per speaker); when the
    /// speaker talks the other language, the captions switch streams and replay the turn from its start.
    public struct AutoLanguage: Sendable {
        public var ru: GigaAMRNNTEngine
        public var en: ParakeetEngine
        public var latency: ParakeetEngine.StreamingLatency = .ms560
        public var hop: Double = 0.32
        /// VAD of the GigaAM stream.
        public var streamVAD: any VoiceActivityDetector
        /// Separate VAD instance that finds speech for the decision.
        public var speechVAD: any VoiceActivityDetector
        public var decisionSpeech = 1.0
        public var maxDecisionSpeech = 2.0
        /// Posterior needed to decide before `maxDecisionSpeech`.
        public var confident = 0.9
        public var checkSpeech = 1.5
        public var speakerSeconds = 20.0
        /// Language before any decision (used only if the stream ends first).
        public var initial: Language = .ru

        public init(ru: GigaAMRNNTEngine, en: ParakeetEngine, streamVAD: any VoiceActivityDetector,
                    speechVAD: any VoiceActivityDetector) {
            self.ru = ru
            self.en = en
            self.streamVAD = streamVAD
            self.speechVAD = speechVAD
        }
    }

    /// `committed`: new text to append (starts with a space between words); `volatile`: current unstable tail;
    /// `words`: the committed words with stream-relative times (RU and EN captions), for speaker attribution.
    public struct Update: Sendable {
        public var committed: String
        public var volatile: String
        public var words: [StreamWord] = []
        /// Language of the text (nil: fixed-language source).
        public var language: Language?
        /// The volatile tail's words with stream-relative times.
        public var volatileWords: [StreamWord] = []
    }

    let source: Source
    private var labels: [LiveSpeakerLabels] = []
    /// Developer metrics (Debug tools); nil = off.
    private var probe: LiveProbe?
    /// Real time of the first chunk: the audio clock's origin for word latencies.
    private var anchor: Timestamp?
    private var consumedSamples = 0
    private var computeMs = 0.0
    private var meter = CaptionWordMeter()
    /// Chunks processed so far (benches feed in lockstep).
    public private(set) var consumedChunks = 0

    public init(engine: ParakeetEngine, latency: ParakeetEngine.StreamingLatency = .ms560) {
        source = .parakeet(engine, latency)
    }

    public init(engine: GigaAMRNNTEngine, hop: Double = 0.32, vad: any VoiceActivityDetector = EnergyVAD()) {
        source = .gigaAM(engine, hop: hop, vad: vad)
    }

    public init(auto: AutoLanguage) {
        source = .auto(auto)
    }

    /// Captions from Apple's SpeechTranscriber; `engine` must be prepared (`SpeechTranscriberEngine.prepare`).
    public init(apple engine: SpeechTranscriberEngine) {
        source = .apple(engine)
    }

    /// Confirmed live speaker labels (auto mode re-checks the language per speaker; ignored otherwise).
    public func addSpeakerLabels(_ new: LiveSpeakerLabels) {
        if case .auto = source, !new.spans.isEmpty { labels.append(new) }
    }

    private func takeLabels() -> [LiveSpeakerLabels] {
        defer { labels.removeAll() }
        return labels
    }

    /// Developer metrics for the next `run` (Debug tools): `live.hop_ms` (compute of each push that ran a model pass),
    /// `live.word_first_seen_ms` / `live.word_committed_ms` (word end → first shown at its position / committed,
    /// on the audio clock since the first chunk, so queueing counts), `live.en_commit_lag_ms` (EN: chunk due →
    /// text committed), `live.compute_ms_per_audio_s`, language ID (`live.lid_*`, label `lid_language`).
    public func setProbe(_ probe: LiveProbe?) { self.probe = probe }

    /// Seconds of real time since the first chunk (0 before it).
    private func clock() -> Double { anchor.map { $0.milliseconds(to: .now()) / 1000 } ?? 0 }

    /// Per-chunk bookkeeping for the probe: compute of the push, word latencies of its updates.
    private func measure(_ samples: Int, received: Timestamp, _ updates: [Update]) {
        consumedSamples += samples
        guard let probe else { return }
        let ms = received.milliseconds(to: .now())
        computeMs += ms
        if ms >= 1 { probe.metric("live.hop_ms", ms) }
        let now = clock()
        for update in updates {
            if update.words.isEmpty, update.volatileWords.isEmpty {
                if !update.committed.isEmpty {
                    probe.metric("live.en_commit_lag_ms", max(0, now - Double(consumedSamples) / 16_000) * 1000)
                }
                continue
            }
            let latencies = meter.apply(committed: update.words, volatile: update.volatileWords, now: now)
            for v in latencies.firstSeen { probe.metric("live.word_first_seen_ms", v) }
            for v in latencies.committed { probe.metric("live.word_committed_ms", v) }
        }
    }

    private func finishProbe() {
        guard let probe, consumedSamples > 0 else { return }
        probe.metric("live.compute_ms_per_audio_s", computeMs / (Double(consumedSamples) / 16_000))
        probe.metric("live.audio_s", Double(consumedSamples) / 16_000)
    }

    static func text(_ words: [StreamWord]) -> String { words.map { " " + $0.text }.joined() }

    /// Consumes audio until the source finishes. `onUpdate` receives newly committed text and the volatile tail.
    public func run(_ chunks: AsyncStream<AudioChunk>, onUpdate: @Sendable (Update) async -> Void) async throws {
        switch source {
        case .parakeet(let engine, let latency):
            try await engine.prepareStreaming(latency)
            let stream = try await engine.makeStream(latency)
            var shownTail = ""
            for await chunk in chunks {
                defer { consumedChunks += 1 }
                let received = Timestamp.now()
                if anchor == nil { anchor = received }
                let update = try await stream.push(chunk.samples)
                let tail = Self.text(update.volatile)
                let changed = !update.committed.isEmpty || tail != shownTail
                let out = Update(committed: Self.text(update.committed), volatile: tail, words: update.committed,
                                 volatileWords: update.volatile)
                measure(chunk.samples.count, received: received, changed ? [out] : [])
                guard changed else { continue }
                if !update.committed.isEmpty {
                    PerfRecorder.shared.record("live.chunk_to_caption_ms", received.milliseconds(to: .now()))
                }
                shownTail = tail
                await onUpdate(out)
            }
            let last = try await stream.finishWords()
            finishProbe()
            await onUpdate(Update(committed: Self.text(last.committed), volatile: "", words: last.committed))
        case .gigaAM(let engine, let hop, let vad):
            await vad.reset()
            let stream = engine.makeStream(hop: hop, vad: vad)
            var shownTail = ""
            func text(_ words: [StreamWord]) -> String { words.map { " " + $0.text }.joined() }
            for await chunk in chunks {
                defer { consumedChunks += 1 }
                let received = Timestamp.now()
                if anchor == nil { anchor = received }
                let update = try await stream.push(chunk.samples)
                let tail = text(update.volatile)
                let changed = !update.committed.isEmpty || tail != shownTail
                let out = Update(committed: text(update.committed), volatile: tail, words: update.committed,
                                 volatileWords: update.volatile)
                measure(chunk.samples.count, received: received, changed ? [out] : [])
                guard changed else { continue }
                if !update.committed.isEmpty {
                    PerfRecorder.shared.record("live.chunk_to_caption_ms", received.milliseconds(to: .now()))
                }
                shownTail = tail
                await onUpdate(out)
            }
            let last = try await stream.finish()
            finishProbe()
            await onUpdate(Update(committed: text(last.committed), volatile: "", words: last.committed))
        case .auto(let config):
            try await config.en.prepareStreaming(config.latency)
            let auto = AutoLanguageCaptions(config, probe: probe)
            await auto.reset()
            for await chunk in chunks {
                defer { consumedChunks += 1 }
                let received = Timestamp.now()
                if anchor == nil { anchor = received }
                let updates = try await auto.push(chunk.samples, labels: takeLabels())
                measure(chunk.samples.count, received: received, updates)
                for update in updates {
                    if !update.committed.isEmpty {
                        PerfRecorder.shared.record("live.chunk_to_caption_ms", received.milliseconds(to: .now()))
                    }
                    await onUpdate(update)
                }
            }
            let last = try await auto.finish()
            finishProbe()
            for update in last { await onUpdate(update) }
        case .apple(let engine):
            // Only reachable with a prepared engine, which needs macOS 26 (`SpeechTranscriberEngine.prepare`).
            guard #available(macOS 26, *) else { throw SorokaError.unsupported("\(engine.descriptor.id) \(engine.language)") }
            let stream = try await AppleCaptionStream(language: engine.language)
            for await chunk in chunks {
                defer { consumedChunks += 1 }
                let received = Timestamp.now()
                if anchor == nil { anchor = received }
                let update = try stream.push(chunk.samples)
                measure(chunk.samples.count, received: received, update.map { [$0] } ?? [])
                if let update { await onUpdate(update) }
            }
            let last = try await stream.finish()
            finishProbe()
            if let last { await onUpdate(last) }
        }
    }
}

let captionsLog = Logger(subsystem: "com.grshn.soroka", category: "captions")

/// State machine of `LiveCaptions.AutoLanguage` (one per `run`).
actor AutoLanguageCaptions {
    enum Current {
        case ru(GigaAMRNNTEngine.Stream)
        case en(ParakeetEngine.Stream)
    }

    let config: LiveCaptions.AutoLanguage
    let identifier: LanguageIdentifier
    let probe: LiveProbe?
    static let rate = 16_000
    /// Audio kept for replays (seconds).
    static let historySeconds = 30.0

    private(set) var language: Language?
    private var current: Current?
    /// Absolute sample where the current stream's audio starts.
    private var streamStart = 0
    private var shownTail = ""

    private var history: [Float] = []
    private var historyStart = 0
    private var total = 0
    private var vadPosition = 0
    private var normalizer = VADInputNormalizer()
    /// Speech frames (absolute start sample) since the decision window opened.
    private var onset: Int?
    private var speechFrames = 0
    private var lastAttempt = 0.0

    // Speaker re-checks.
    private var spans: [SpeakerSpan] = []
    private var evidence: [Int: LanguageEvidence] = [:]
    private var turnSpeaker: Int?
    private var turnStart = 0.0
    private var turnSpans: [SpeakerSpan] = []
    private var turnChecked = false
    /// Decisions made (benches).
    private(set) var switches = 0

    init(_ config: LiveCaptions.AutoLanguage, probe: LiveProbe? = nil) {
        self.config = config
        self.probe = probe
        identifier = LanguageIdentifier(ru: config.ru, en: config.en)
    }

    func reset() async {
        await config.speechVAD.reset()
        normalizer.reset()
    }

    func push(_ samples: [Float], labels: [LiveSpeakerLabels]) async throws -> [LiveCaptions.Update] {
        history += samples
        total += samples.count
        var out: [LiveCaptions.Update] = []
        if language == nil {
            out += try await decide()
        } else {
            out += try await feed(samples)
        }
        for l in labels { out += try await speakers(l) }
        trimHistory()
        return out
    }

    func finish() async throws -> [LiveCaptions.Update] {
        if language == nil, onset != nil {
            // The stream ended inside the decision window: decide on what there is.
            let decision = try await identifier.identify(audio(from: max(historyStart, (onset ?? 0) - 1_600)))
            return try await start(decision.language, from: max(historyStart, (onset ?? 0) - Int(0.5 * Double(Self.rate))))
                + flush()
        }
        return try await flush()
    }

    private func flush() async throws -> [LiveCaptions.Update] {
        switch current {
        case .ru(let stream):
            let last = try await stream.finish()
            let words = offset(last.committed)
            return [LiveCaptions.Update(committed: text(words), volatile: "", words: words, language: .ru)]
        case .en(let stream):
            let words = offset(try await stream.finishWords().committed)
            return words.isEmpty ? [] : [LiveCaptions.Update(committed: text(words), volatile: "", words: words, language: .en)]
        case nil:
            return []
        }
    }

    // MARK: First decision

    private func decide() async throws -> [LiveCaptions.Update] {
        let vad = config.speechVAD
        let frame = vad.frameSize
        while vadPosition + frame <= total {
            let from = vadPosition - historyStart
            let p = try await vad.speechProbability(normalizer.process(Array(history[from..<from + frame])))
            if p >= 0.5 {
                if onset == nil { onset = vadPosition }
                speechFrames += 1
            }
            vadPosition += frame
        }
        guard let onset else { return [] }
        let speech = Double(speechFrames * frame) / Double(Self.rate)
        guard speech >= config.decisionSpeech, speech - lastAttempt >= 0.25 else { return [] }
        lastAttempt = speech
        let started = Timestamp.now()
        let decision = try await identifier.identify(audio(from: max(historyStart, onset - 1_600)))
        let lidMs = started.milliseconds(to: .now())
        PerfRecorder.shared.record("live.lid_ms", lidMs)
        probe?.metric("live.lid_ms", lidMs)
        guard decision.confidence >= config.confident || speech >= config.maxDecisionSpeech else { return [] }
        PerfRecorder.shared.record("live.lid_speech_s", speech)
        if let probe {
            probe.metric("live.lid_speech_s", speech)
            probe.metric("live.lid_decided_at_s", Double(total) / Double(Self.rate))
            probe.metric("live.lid_confidence", decision.confidence)
            probe.label("lid_language", decision.language.rawValue)
        }
        captionsLog.info("captions language \(decision.language.rawValue, privacy: .public) (p \(decision.confidence, format: .fixed(precision: 3))) after \(speech, format: .fixed(precision: 2)) s of speech")
        return try await start(decision.language, from: max(historyStart, onset - Int(0.5 * Double(Self.rate))))
    }

    // MARK: Streams

    /// Starts the stream of `language` and replays the buffered audio from absolute sample `from`.
    private func start(_ language: Language, from: Int) async throws -> [LiveCaptions.Update] {
        self.language = language
        streamStart = from
        shownTail = ""
        switch language {
        case .ru:
            await config.streamVAD.reset()
            current = .ru(config.ru.makeStream(hop: config.hop, vad: config.streamVAD))
        case .en:
            current = .en(try await config.en.makeStream(config.latency))
        }
        return try await feed(audio(from: from))
    }

    private func feed(_ samples: [Float]) async throws -> [LiveCaptions.Update] {
        switch current {
        case .ru(let stream):
            let update = try await stream.push(samples)
            let tail = text(update.volatile)
            guard !update.committed.isEmpty || tail != shownTail else { return [] }
            shownTail = tail
            let words = offset(update.committed)
            return [LiveCaptions.Update(committed: text(words), volatile: tail, words: words, language: .ru,
                                        volatileWords: offset(update.volatile))]
        case .en(let stream):
            let update = try await stream.push(samples)
            let tail = text(update.volatile)
            guard !update.committed.isEmpty || tail != shownTail else { return [] }
            shownTail = tail
            let words = offset(update.committed)
            return [LiveCaptions.Update(committed: text(words), volatile: tail, words: words, language: .en,
                                        volatileWords: offset(update.volatile))]
        case nil:
            return []
        }
    }

    /// Drops the current stream's unfinished text and restarts in `language` from the start of the speaker's turn:
    /// the turn is captioned again in the right language (words the old stream already finalized stay on screen).
    private func switchTo(_ language: Language, turnStart: Double) async throws -> [LiveCaptions.Update] {
        guard language != self.language else { return [] }
        switches += 1
        PerfRecorder.shared.record("live.lid_switches", 1)
        probe?.metric("live.lid_switch_at_s", Double(total) / Double(Self.rate))
        probe?.label("lid_language_last", language.rawValue)
        captionsLog.info("captions language → \(language.rawValue, privacy: .public) for a speaker")
        let from = min(total, max(historyStart, Int((turnStart - 0.3) * Double(Self.rate))))
        let clear = LiveCaptions.Update(committed: "", volatile: "", language: language)
        return [clear] + (try await start(language, from: from))
    }

    // MARK: Speakers

    private func speakers(_ labels: LiveSpeakerLabels) async throws -> [LiveCaptions.Update] {
        var out: [LiveCaptions.Update] = []
        for span in labels.spans where span.end > span.start {
            if span.speaker != turnSpeaker {
                turnSpeaker = span.speaker
                turnStart = span.start
                turnSpans = []
                turnChecked = false
                if let known = evidence[span.speaker]?.language, language != nil, known != language {
                    out += try await switchTo(known, turnStart: span.start)
                }
            }
            turnSpans.append(span)
            spans.append(span)
            if spans.count > 400 { spans.removeFirst(spans.count - 400) }
            let speech = turnSpans.reduce(0) { $0 + $1.end - $1.start }
            let e = evidence[span.speaker] ?? LanguageEvidence()
            guard language != nil, !turnChecked, speech >= config.checkSpeech, e.seconds < config.speakerSeconds else { continue }
            turnChecked = true
            let clip = turnAudio()
            guard clip.count >= Self.rate else { continue }
            let started = Timestamp.now()
            let decision = try await identifier.identify(clip)
            PerfRecorder.shared.record("live.lid_ms", started.milliseconds(to: .now()))
            probe?.metric("live.lid_speaker_ms", started.milliseconds(to: .now()))
            var updated = e
            updated.add(decision)
            evidence[span.speaker] = updated
            let chosen = updated.choose(decision)
            if chosen != language { out += try await switchTo(chosen, turnStart: turnStart) }
        }
        return out
    }

    /// The current turn's speech (its spans) still in the history, ≤ 30 s.
    private func turnAudio() -> [Float] {
        var clip: [Float] = []
        for s in turnSpans {
            let from = max(historyStart, Int(s.start * Double(Self.rate))), to = min(total, Int(s.end * Double(Self.rate)))
            guard to > from else { continue }
            clip += history[(from - historyStart)..<(to - historyStart)]
        }
        return Array(clip.suffix(30 * Self.rate))
    }

    // MARK: Helpers

    private func audio(from: Int) -> [Float] {
        Array(history[max(0, from - historyStart)...])
    }

    private func trimHistory() {
        var keepFrom = total - Int(Self.historySeconds * Double(Self.rate))
        if language == nil, let onset { keepFrom = min(keepFrom, onset - Self.rate) }
        if language == nil, onset == nil { keepFrom = max(keepFrom, total - Self.rate) } // silence: keep 1 s
        if language == nil { keepFrom = min(keepFrom, vadPosition) }
        let drop = min(keepFrom - historyStart, history.count)
        guard drop > 0 else { return }
        history.removeFirst(drop)
        historyStart += drop
    }

    private func offset(_ words: [StreamWord]) -> [StreamWord] {
        let base = Double(streamStart) / Double(Self.rate)
        return words.map { StreamWord(text: $0.text, start: $0.start + base, end: $0.end + base) }
    }

    private func text(_ words: [StreamWord]) -> String { words.map { " " + $0.text }.joined() }
}

/// Developer metrics sink (Debug tools: `DevCapture.captionsSession`); values are numbers and short labels only,
/// never text or audio. Called from the captions / speaker tasks.
public struct LiveProbe: Sendable {
    public var metric: @Sendable (String, Double) -> Void
    public var label: @Sendable (String, String) -> Void

    public init(metric: @escaping @Sendable (String, Double) -> Void, label: @escaping @Sendable (String, String) -> Void = { _, _ in }) {
        self.metric = metric
        self.label = label
    }
}

/// Word latencies of captions with word times (RU), as `soroka-bench asr-stream` measures them: per committed word,
/// word end → a word first shown at its position (committed + volatile, by index) and word end → committed. `now` and
/// the word times share the audio clock (seconds since the first chunk).
public struct CaptionWordMeter: Sendable {
    private var committedCount = 0
    private var firstSeen: [Double] = []

    public init() {}

    /// Latencies (ms) of the words `committed` by this update.
    public mutating func apply(committed: [StreamWord], volatile: [StreamWord], now: Double) -> (firstSeen: [Double], committed: [Double]) {
        let shown = committedCount + committed.count + volatile.count
        while firstSeen.count < shown { firstSeen.append(now) }
        var seen: [Double] = [], done: [Double] = []
        for (k, word) in committed.enumerated() {
            seen.append(max(0, firstSeen[committedCount + k] - word.end) * 1000)
            done.append(max(0, now - word.end) * 1000)
        }
        committedCount += committed.count
        return (seen, done)
    }
}
