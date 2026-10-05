import Foundation
import SorokaCore
import SorokaInference
import SorokaMetrics

/// What the user saw while dictating, word by word (developer tools; mirrors the bench's `WordTiming.Display`):
/// inserted segments followed by the live partial. A word counts as visible from the first moment it appeared at its
/// position with its final spelling (case and punctuation ignored), and as inserted when its segment landed.
public struct DictationWordTimeline: Sendable {
    private var segmentWords: [String] = []
    private var partialWords: [String] = []
    private var shown: [Int: (key: String, at: Timestamp)] = [:]
    /// Word position range of each delivered segment (by segment index).
    private var segmentPositions: [Int: Range<Int>] = [:]
    private var insertedAt: [Int: Timestamp] = [:]
    public private(set) var partialUpdates = 0
    public private(set) var rewrites = 0

    public init() {}

    /// Word without case and punctuation ("Здесь." ≈ "здесь").
    public static func key<S: StringProtocol>(_ word: S) -> String { word.lowercased().filter { $0.isLetter || $0.isNumber } }

    static func words(_ text: String) -> [String] {
        text.split(whereSeparator: \.isWhitespace).map(key).filter { !$0.isEmpty }
    }

    public mutating func apply(_ event: DictationEvent, at time: Timestamp = .now()) {
        switch event {
        case .segment(let segment):
            let words = Self.words(segment.text)
            segmentPositions[segment.index] = segmentWords.count..<segmentWords.count + words.count
            segmentWords += words
            partialWords = []
            refresh(at: time, cleared: true)
        case .partial(let partial):
            if partial.isEmpty {
                partialWords = []
                refresh(at: time, cleared: true)
            } else {
                partialUpdates += 1
                let next = Self.words(partial.text)
                for (i, w) in partialWords.enumerated() where i < next.count && next[i] != w { rewrites += 1 }
                partialWords = next
                refresh(at: time, cleared: false)
            }
        }
    }

    /// The segment's text landed in the field.
    public mutating func inserted(segment index: Int, at time: Timestamp = .now()) {
        insertedAt[index] = time
    }

    private mutating func refresh(at time: Timestamp, cleared: Bool) {
        let now = segmentWords + partialWords
        for (i, w) in now.enumerated() where shown[i]?.key != w { shown[i] = (w, time) }
        if !cleared { for i in shown.keys where i >= now.count { shown[i] = nil } }
    }

    /// Per-word latencies (ms) from the end of the spoken word to visible / inserted. `alignment`: words with end times
    /// in seconds from sample 0 (RNN-T emission frames, ±40 ms); `origin`: when sample 0 was recorded.
    public func latencies(alignment: [(word: String, end: Double)], origin: Timestamp) -> (visible: [Double], inserted: [Double]) {
        guard !alignment.isEmpty else { return ([], []) }
        let final = segmentWords
        let reference = alignment.map { Self.key($0.word) }
        var insertedByPosition: [Int: Timestamp] = [:]
        for (index, range) in segmentPositions { if let t = insertedAt[index] { for i in range { insertedByPosition[i] = t } } }
        var visible: [Double] = [], inserted: [Double] = []
        for (i, j) in Self.lcs(final, reference) {
            let spokenMs = alignment[j].end * 1000
            if let seen = shown[i], seen.key == final[i] { visible.append(max(0, origin.milliseconds(to: seen.at) - spokenMs)) }
            if let t = insertedByPosition[i] { inserted.append(max(0, origin.milliseconds(to: t) - spokenMs)) }
        }
        return (visible, inserted)
    }

    /// Index pairs of a longest common subsequence.
    static func lcs(_ a: [String], _ b: [String]) -> [(Int, Int)] {
        guard !a.isEmpty, !b.isEmpty else { return [] }
        var table = [[Int]](repeating: [Int](repeating: 0, count: b.count + 1), count: a.count + 1)
        for i in stride(from: a.count - 1, through: 0, by: -1) {
            for j in stride(from: b.count - 1, through: 0, by: -1) {
                table[i][j] = a[i] == b[j] ? table[i + 1][j + 1] + 1 : max(table[i + 1][j], table[i][j + 1])
            }
        }
        var pairs: [(Int, Int)] = []
        var i = 0, j = 0
        while i < a.count, j < b.count {
            if a[i] == b[j] {
                pairs.append((i, j))
                i += 1
                j += 1
            } else if table[i + 1][j] >= table[i][j + 1] {
                i += 1
            } else {
                j += 1
            }
        }
        return pairs
    }
}

/// Developer-probe hooks shared by the app (DevTools) and the bench (`perf-dictation --dev-probe`): the same marks
/// and word timeline on both sides, so the bench validates the app's waterfall rather than a copy of it.
public struct DictationDevRecorder: Sendable {
    /// `.insertEnd` payload `b`.
    public enum InsertMethod: Int, Sendable { case accessibility, pasteboard, inApp }

    public private(set) var timeline = DictationWordTimeline()

    public init() {}

    /// Every pipeline event as the overlay/HUD shows it.
    public mutating func shown(_ event: DictationEvent, at time: Timestamp = .now()) {
        if case .partial(let partial) = event, !partial.isEmpty {
            let stable = partial.stable.split(whereSeparator: \.isWhitespace).count
            let volatile = partial.volatile.split(whereSeparator: \.isWhitespace).count
            DevProbe.mark(.partialShown, at: time, a: stable, b: volatile, c: partial.text.count)
        }
        timeline.apply(event, at: time)
    }

    public func insertionStarted(_ index: Int) {
        DevProbe.mark(.insertStart, a: index)
    }

    public mutating func insertionEnded(_ index: Int, method: InsertMethod, at time: Timestamp) {
        DevProbe.mark(.insertEnd, at: time, a: index, b: method.rawValue)
        timeline.inserted(segment: index, at: time)
    }

    /// Word end times from an offline RNN-T pass per segment cut (the same audio the segments were cut from).
    public func wordLatencies(_ log: DevEventLog, audio: [Float], rnnt: GigaAMRNNTEngine?) async
        -> (visible: [Double], inserted: [Double]) {
        guard let rnnt, let origin = log.audioOrigin else { return ([], []) }
        var alignment: [(word: String, end: Double)] = []
        for cut in log.all(.segmentCut) {
            let range = Int(cut.value)..<min(Int(cut.value2), audio.count)
            guard !range.isEmpty else { continue }
            let words = (try? await rnnt.alignWords(Array(audio[range]), offsetSamples: range.lowerBound)) ?? []
            alignment += words.map { ($0.text, $0.end / log.audioSpeed) }  // audio → wall-clock seconds
        }
        return timeline.latencies(alignment: alignment, origin: origin)
    }
}

/// Turns a dictation's `DevEventLog` into a waterfall + journal record (all times in ms from Fn down).
public enum DictationWaterfall {
    public enum Lane {
        public static let fn = "Fn"
        public static let mic = "Микрофон"
        public static let speech = "Речь (VAD)"
        public static let segments = "Сегменты"
        public static let asr = "ASR"
        public static let partials = "Частичные"
        public static let insert = "Вставка"
        public static let all = [fn, mic, speech, segments, asr, partials, insert]
    }

    public static func build(_ log: DevEventLog, words: (visible: [Double], inserted: [Double]) = ([], []),
                             labels: [String: String] = [:], date: Date = Date()) -> DevSessionRecord {
        let events = log.events
        guard let zero = (log.first(.fnDown) ?? events.first)?.time else {
            return DevSessionRecord(kind: "dictation", date: date, labels: labels)
        }
        func ms(_ t: Timestamp) -> Double { zero.milliseconds(to: t) }
        func ms(_ e: DevEvent?) -> Double? { e.map { ms($0.time) } }
        /// Audio sample index → ms (needs the audio clock; else nil).
        func sampleMs(_ s: Int32) -> Double? { log.audioOrigin.map { ms($0) + log.audioMilliseconds(ofSample: Double(s)) } }

        var spans: [DevSpan] = []
        var points: [DevPoint] = []
        var metrics: [String: Double] = [:]
        var samples: [String: [Double]] = [:]
        func add(_ key: String, _ v: Double?) { if let v, v.isFinite { samples[key, default: []].append(v) } }

        let fnUp = ms(log.first(.fnUp))
        let captureStop = log.first(.captureStopped)
        if let fnUp { spans.append(DevSpan(lane: Lane.fn, label: "Fn удерживается", start: 0, end: fnUp)) }

        // Microphone
        if let b = ms(log.first(.micStartBegin)), let e = ms(log.first(.micStartEnd)) {
            spans.append(DevSpan(lane: Lane.mic, label: "запуск AVAudioEngine", start: b, end: e))
            metrics["mic_engine_start_ms"] = e - b
            metrics["fn_down_to_mic_started_ms"] = e
        }
        if let first = ms(log.first(.firstIOBuffer)) {
            spans.append(DevSpan(lane: Lane.mic, label: "речь до первого сэмпла (потеряна)", start: 0, end: first))
            metrics["fn_down_to_first_sample_ms"] = first
        }
        if let chunk = ms(log.first(.firstChunk)) {
            points.append(DevPoint(lane: Lane.mic, label: "первый звук в конвейере", t: chunk))
            metrics["fn_down_to_first_chunk_ms"] = chunk
        }
        if let stop = ms(captureStop) {
            points.append(DevPoint(lane: Lane.mic, label: "запись остановлена", t: stop))
            if let fnUp { metrics["fn_up_to_capture_stop_ms"] = stop - fnUp }
            metrics["audio_s"] = Double(captureStop!.a) / 16_000
        }

        // Speech (VAD) — in audio time when the audio clock is known.
        var open: DevEvent?
        for e in events where e.kind == .speechStart || e.kind == .speechEnd {
            if e.kind == .speechStart { open = e; continue }
            guard let s = open else { continue }
            open = nil
            if let a = sampleMs(s.a), let b = sampleMs(e.a) { spans.append(DevSpan(lane: Lane.speech, label: "речь", start: a, end: b)) }
            else { spans.append(DevSpan(lane: Lane.speech, label: "речь (по времени обработки)", start: ms(s.time), end: ms(e.time))) }
        }
        if let s = open, let a = sampleMs(s.a), let end = captureStop.flatMap({ sampleMs($0.a) }) {
            spans.append(DevSpan(lane: Lane.speech, label: "речь", start: a, end: end))
        }

        // ASR passes
        let kinds = ["сегмент", "спекуляция", "частичная"]
        var passEnd: [Int32: Double] = [:]
        var passKind: [Int32: Int32] = [:]
        var compute: [Int32: (enc: Double, dec: Double)] = [:]
        for e in events where e.kind == .asrCompute { compute[e.a] = (e.value, e.value2) }
        let starts = Dictionary(events.filter { $0.kind == .asrStart }.map { ($0.a, $0) }, uniquingKeysWith: { a, _ in a })
        var totalCompute = 0.0
        for e in events where e.kind == .asrEnd {
            guard let s = starts[e.a] else { continue }
            let a = ms(s.time), b = ms(e.time)
            passEnd[e.a] = b
            passKind[e.a] = s.b
            let kind = kinds[Int(max(0, min(2, s.b)))]
            let cancelled = e.b != 0
            // Live partial passes run beside segment passes: their own lane keeps the ASR lane readable.
            let lane = s.b == 2 ? Lane.partials : Lane.asr
            if let c = compute[e.a] {
                spans.append(DevSpan(lane: lane, label: "\(kind): энкодер", start: max(a, b - c.dec - c.enc), end: b - c.dec))
                spans.append(DevSpan(lane: lane, label: "\(kind): декодер", start: b - c.dec, end: b))
                totalCompute += c.enc + c.dec
                if s.b != 2 { add("asr_encoder_ms", c.enc); add("asr_decoder_ms", c.dec) }
            } else {
                spans.append(DevSpan(lane: lane, label: cancelled ? "\(kind): отменена" : kind, start: a, end: b))
            }
            if !cancelled { add(["asr_segment_pass_ms", "asr_speculation_pass_ms", "asr_partial_pass_ms"][Int(max(0, min(2, s.b)))], b - a) }
        }
        metrics["asr_passes"] = Double(starts.count)
        metrics["asr_compute_ms_total"] = totalCompute

        // Segments: speech end → cut → text ready → inserted.
        let insertStarts = Dictionary(events.filter { $0.kind == .insertStart }.map { ($0.a, $0) }, uniquingKeysWith: { a, _ in a })
        let insertEnds = Dictionary(events.filter { $0.kind == .insertEnd }.map { ($0.a, $0) }, uniquingKeysWith: { a, _ in a })
        let cuts = events.filter { $0.kind == .segmentCut }
        for cut in cuts {
            let t = ms(cut.time)
            let atRelease = cut.c & 1 != 0
            let speechEnd = ms(Timestamp(ticks: cut.ticks2))
            if !atRelease {
                spans.append(DevSpan(lane: Lane.segments, label: "конец речи → нарезка №\(cut.a)", start: speechEnd, end: t))
                add("speech_end_to_cut_ms", t - speechEnd)
            }
            let ready = passEnd[cut.b]
            if let ready {
                spans.append(DevSpan(lane: Lane.segments, label: "нарезка → текст №\(cut.a)", start: t, end: max(t, ready)))
                add("cut_to_text_ms", max(0, ready - t))
            }
            if let s = insertStarts[cut.a], let e = insertEnds[cut.a] {
                let a = ms(s.time), b = ms(e.time)
                spans.append(DevSpan(lane: Lane.insert, label: e.b == 1 ? "вставка №\(cut.a) (буфер обмена)" : "вставка №\(cut.a)",
                                     start: a, end: b))
                add("insert_ms", b - a)
                if let ready { add("text_to_insert_start_ms", a - max(t, ready)) }
                add("cut_to_inserted_ms", b - t)
                if !atRelease { add("speech_end_to_inserted_ms", b - speechEnd) }
            }
        }
        metrics["segments"] = Double(cuts.count)
        metrics["turn_commits"] = Double(cuts.filter { $0.c & 2 != 0 }.count)
        for e in events where e.kind == .turnCheck {
            points.append(DevPoint(lane: Lane.segments, label: "Smart Turn", t: ms(e.time), value: e.value, value2: e.value2))
            add("turn_ms", e.value)
        }

        // Partials shown
        let partials = events.filter { $0.kind == .partialShown }
        var previous: Double?
        for p in partials {
            let t = ms(p.time)
            points.append(DevPoint(lane: Lane.partials, label: "частичная", t: t, value: Double(p.a), value2: Double(p.b)))
            if let previous { add("partial_interval_ms", t - previous) }
            previous = t
        }
        metrics["partials"] = Double(partials.count)
        if let first = partials.first { metrics["fn_down_to_first_partial_ms"] = ms(first.time) }

        if let post = ms(log.first(.postProcessed)) {
            points.append(DevPoint(lane: Lane.segments, label: "текст готов", t: post))
            if let fnUp { metrics["fn_up_to_text_ms"] = post - fnUp }
        }
        if let fnUp, let last = events.filter({ $0.kind == .insertEnd }).map({ ms($0.time) }).max() {
            spans.append(DevSpan(lane: Lane.fn, label: "Fn↑ → последняя вставка", start: fnUp, end: max(fnUp, last)))
            metrics["fn_up_to_last_insert_ms"] = max(0, last - fnUp)
        }
        if !words.visible.isEmpty { samples["word_visible_ms"] = words.visible }
        if !words.inserted.isEmpty { samples["word_inserted_ms"] = words.inserted }
        metrics["dropped_events"] = Double(log.dropped)
        return DevSessionRecord(kind: "dictation", date: date, labels: labels, metrics: metrics, samples: samples,
                                spans: spans, points: points)
    }
}
