import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// A confirmed live speaker label: speech in [start, end) seconds since the stream started belongs to `speaker`
/// (0, 1, … in order of first appearance). Spans are emitted in time order and never revised.
public struct SpeakerSpan: Sendable, Hashable {
    public var start: Double
    public var end: Double
    public var speaker: Int

    public init(start: Double, end: Double, speaker: Int) {
        self.start = start
        self.end = end
        self.speaker = speaker
    }
}

/// Output of one `feed`: newly confirmed spans and how far (seconds) the timeline is decided — speech before
/// `decidedUntil` that is not covered by a span is unlabelled (silence or not attributable).
public struct LiveSpeakerLabels: Sendable {
    public var spans: [SpeakerSpan] = []
    public var decidedUntil: Double = 0
}

/// Live speaker labelling for captions: 16 kHz audio in, confirmed speaker spans out (≈ 1–1.5 s behind).
public protocol LiveSpeakerLabeller: AnyObject, Sendable {
    func feed(_ samples16k: [Float]) async throws -> LiveSpeakerLabels
    func finish() async throws -> LiveSpeakerLabels
}

// MARK: - Turn smoothing

/// Hysteresis + minimum-turn smoothing of per-frame speaker scores (fixed frame step).
/// A different speaker becomes current only after dominating `minTurn` seconds of speech (frames are held meanwhile
/// and then labelled with the winner), so short blips never start a new caption line. Silence is neutral.
public struct SpeakerTurnSmoother: Sendable {
    public struct Config: Sendable {
        /// Score above which a speaker counts as active.
        public var threshold: Float = 0.5
        /// Speech (seconds) a new speaker must dominate before the switch is confirmed; 0 = raw argmax.
        public var minTurn: Double = 0.5
        /// Speech of the current speaker (seconds) that cancels a pending switch.
        public var tolerance: Double = 0.2
        /// A pending switch older than this (seconds) is decided by the majority of its speech frames.
        public var maxPending: Double = 1.5
        /// Another speaker must beat the current one by this much to be dominant while both are active.
        public var margin: Float = 0.1

        public init(threshold: Float = 0.5, minTurn: Double = 0.5, tolerance: Double = 0.2, maxPending: Double = 1.5,
                    margin: Float = 0.1) {
            self.threshold = threshold
            self.minTurn = minTurn
            self.tolerance = tolerance
            self.maxPending = maxPending
            self.margin = margin
        }
    }

    public let config: Config
    public let step: Double
    private(set) var current: Int?
    private var candidate: Int?
    private var candidateSpeech = 0.0, againstSpeech = 0.0
    private var pending: [(index: Int, dominant: Int?)] = []
    /// Frames processed so far.
    public private(set) var frames = 0

    public init(step: Double, config: Config = Config()) {
        self.step = step
        self.config = config
    }

    /// Feeds the scores of the next frame; returns spans that became final.
    public mutating func push(_ scores: [Float]) -> [SpeakerSpan] {
        let index = frames
        frames += 1
        let dominant = dominant(scores)
        var out: [SpeakerSpan] = []
        if candidate == nil {
            if let d = dominant, d != current {
                if config.minTurn <= 0 {
                    current = d
                    label(index, d, &out)
                } else {
                    candidate = d
                    candidateSpeech = step
                    againstSpeech = 0
                    pending = [(index, d)]
                }
            } else {
                label(index, dominant == nil ? nil : current, &out)
            }
            return out
        }
        pending.append((index, dominant))
        if dominant == candidate { candidateSpeech += step } else if dominant != nil { againstSpeech += step }
        if candidateSpeech >= config.minTurn - 1e-9 {
            switchTo(candidate!, &out)
        } else if againstSpeech >= config.tolerance - 1e-9 || Double(pending.count) * step > config.maxPending {
            if candidateSpeech > againstSpeech && (Double(pending.count) * step > config.maxPending) {
                switchTo(candidate!, &out)
            } else {
                cancel(&out)
            }
        }
        return out
    }

    /// A speaker index merged into another one: the held and current state follow it.
    public mutating func rename(_ from: Int, to: Int) -> [SpeakerSpan] {
        if current == from { current = to }
        if candidate == from { candidate = to }
        pending = pending.map { ($0.index, $0.dominant == from ? to : $0.dominant) }
        var out: [SpeakerSpan] = []
        if candidate != nil && candidate == current { cancel(&out) }
        return out
    }

    /// Flushes held frames.
    public mutating func finish() -> [SpeakerSpan] {
        var out: [SpeakerSpan] = []
        if candidate != nil {
            if candidateSpeech > againstSpeech { switchTo(candidate!, &out) } else { cancel(&out) }
        }
        return out
    }

    /// End time (seconds) up to which every frame has been labelled (held frames excluded).
    public var decidedUntil: Double { Double(pending.first?.index ?? frames) * step }

    private func dominant(_ scores: [Float]) -> Int? {
        guard let best = scores.indices.max(by: { scores[$0] < scores[$1] }), scores[best] > config.threshold else { return nil }
        if let c = current, c != best, c < scores.count, scores[c] > config.threshold, scores[best] - scores[c] < config.margin {
            return c
        }
        return best
    }

    private mutating func switchTo(_ speaker: Int, _ out: inout [SpeakerSpan]) {
        current = speaker
        for frame in pending { label(frame.index, frame.dominant == nil ? nil : speaker, &out) }
        resetPending()
    }

    private mutating func cancel(_ out: inout [SpeakerSpan]) {
        for frame in pending { label(frame.index, frame.dominant == nil ? nil : current, &out) }
        resetPending()
    }

    private mutating func resetPending() {
        pending = []
        candidate = nil
        candidateSpeech = 0
        againstSpeech = 0
    }

    /// Labels one frame; consecutive frames of one speaker within a call are merged into one span.
    private func label(_ index: Int, _ speaker: Int?, _ out: inout [SpeakerSpan]) {
        guard let s = speaker else { return }
        let start = Double(index) * step
        if let last = out.last, last.speaker == s, abs(last.end - start) < step / 2 {
            out[out.count - 1].end = start + step
        } else {
            out.append(SpeakerSpan(start: start, end: start + step, speaker: s))
        }
    }
}

// MARK: - LS-EEND

/// LS-EEND frames (100 ms) → smoothed spans. `minTurn: 0` reproduces the old per-frame argmax behaviour.
public final class LSEENDLabeller: LiveSpeakerLabeller, @unchecked Sendable {
    let stream: LSEENDDiarizer.Stream
    var smoother: SpeakerTurnSmoother
    /// LS-EEND slots in order of first confirmed appearance → 0, 1, …
    private var order: [Int: Int] = [:]

    public init(diarizer: LSEENDDiarizer, smoothing: SpeakerTurnSmoother.Config = .init()) throws {
        stream = try diarizer.makeStream()
        smoother = SpeakerTurnSmoother(step: 0.1, config: smoothing)
    }

    public func feed(_ samples16k: [Float]) async throws -> LiveSpeakerLabels {
        let frames = try await stream.feed(samples16k)
        return labels(frames.flatMap { smoother.push($0) })
    }

    public func finish() async throws -> LiveSpeakerLabels {
        let frames = try await stream.finish()
        var spans = frames.flatMap { smoother.push($0) }
        spans += smoother.finish()
        var out = labels(spans)
        out.decidedUntil = .infinity
        return out
    }

    private func labels(_ spans: [SpeakerSpan]) -> LiveSpeakerLabels {
        LiveSpeakerLabels(spans: spans.map { span in
            var s = span
            if order[span.speaker] == nil { order[span.speaker] = order.count }
            s.speaker = order[span.speaker]!
            return s
        }, decidedUntil: smoother.decidedUntil)
    }
}

/// Nemotron 3 Diarization (streaming Sortformer, 8 slots, 10 ms frames, ~1 s latency) with the same turn smoothing.
/// Best live separation on Russian YouTube conversations (DER 13–16 vs 19.8 embeddings, 30.8 LS-EEND).
public final class NemotronLabeller: LiveSpeakerLabeller, @unchecked Sendable {
    let stream: NemotronDiarizer.Stream
    var smoother: SpeakerTurnSmoother
    private var order: [Int: Int] = [:]

    public init(diarizer: NemotronDiarizer, smoothing: SpeakerTurnSmoother.Config = .init()) throws {
        stream = try diarizer.makeStream(retainActivity: false)
        smoother = SpeakerTurnSmoother(step: 0.01, config: smoothing)
    }

    public func feed(_ samples16k: [Float]) async throws -> LiveSpeakerLabels {
        let frames = try await stream.feed(samples16k)
        return labels(frames.flatMap { smoother.push($0) })
    }

    public func finish() async throws -> LiveSpeakerLabels {
        let frames = try await stream.finish()
        var spans = frames.flatMap { smoother.push($0) }
        spans += smoother.finish()
        var out = labels(spans)
        out.decidedUntil = .infinity
        return out
    }

    private func labels(_ spans: [SpeakerSpan]) -> LiveSpeakerLabels {
        LiveSpeakerLabels(spans: spans.map { span in
            var s = span
            if order[span.speaker] == nil { order[span.speaker] = order.count }
            s.speaker = order[span.speaker]!
            return s
        }, decidedUntil: smoother.decidedUntil)
    }
}

// MARK: - Online clustering of speaker embeddings

/// Running speaker centroids (sums of L2-normalized embeddings) with a new-speaker threshold and a speaker cap.
public struct OnlineSpeakerClusters: Sendable {
    public struct Config: Sendable {
        /// Cosine similarity below which a confident embedding opens a new speaker.
        public var newSpeaker: Float = 0.35
        public var maxSpeakers = 4
        /// Embeddings with at least this similarity to their assigned centroid update it.
        public var update: Float = 0.45
        /// Two local speakers of one window this similar are one voice split by segmentation: they may share a cluster.
        public var sharePair: Float = 0.6
        /// At the speaker cap, an embedding below `newSpeaker` still joins its best cluster above this.
        public var floor: Float = 0.15
        /// Centroids at least this similar are merged (one voice opened twice). Off by default: on the RU YouTube
        /// set merging at 0.5–0.6 freed slots under the cap and raised DER 19.8 → 23.7–25.0.
        public var merge: Float = 2

        public init(newSpeaker: Float = 0.35, maxSpeakers: Int = 4, update: Float = 0.45, sharePair: Float = 0.6,
                    floor: Float = 0.15, merge: Float = 2) {
            self.merge = merge
            self.newSpeaker = newSpeaker
            self.maxSpeakers = maxSpeakers
            self.update = update
            self.sharePair = sharePair
            self.floor = floor
        }
    }

    public let config: Config
    public private(set) var sums: [[Float]] = []
    private var normalized: [[Float]] = []
    /// Merged-away clusters stay as dead slots so indices are stable.
    private var alive: [Bool] = []

    public init(config: Config = Config()) { self.config = config }

    /// Cluster slots (including merged-away ones); `live` = speakers.
    public var count: Int { sums.count }
    public var live: Int { alive.filter { $0 }.count }

    public static func normalize(_ v: [Float]) -> [Float] {
        let n = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return n > 0 ? v.map { $0 / n } : v
    }

    public func similarity(_ e: [Float], _ k: Int) -> Float { Self.dot(e, normalized[k]) }

    /// Assigns the local speakers of one window to clusters, most reliable first (`weight` = seconds of clean
    /// speech): the most similar cluster not taken by another local speaker of the window (unless the two embeddings
    /// are the same voice, `sharePair`) if similar enough; else a new speaker when `canCreate[i]` and the cap allows;
    /// else — at the cap — the best cluster above `floor`; else nil (not attributable). `update[i]` lets item i
    /// move its centroid.
    public mutating func assign(_ embeddings: [[Float]], weight: [Double], canCreate: [Bool], update: [Bool]) -> [Int?] {
        let items = embeddings.map(Self.normalize)
        var result: [Int?] = Array(repeating: nil, count: items.count)
        for i in items.indices.sorted(by: { weight[$0] > weight[$1] }) {
            let taken = Set(items.indices.compactMap { j -> Int? in
                guard j != i, let k = result[j] else { return nil }
                return Self.dot(items[i], items[j]) >= config.sharePair ? nil : k
            })
            let best = (0..<sums.count).filter { alive[$0] && !taken.contains($0) }.max { similarity(items[i], $0) < similarity(items[i], $1) }
            let sim = best.map { similarity(items[i], $0) } ?? -1
            if let k = best, sim >= config.newSpeaker {
                result[i] = k
                if update[i] && sim >= config.update { add(items[i], to: k) }
            } else if canCreate[i] && live < config.maxSpeakers {
                sums.append([Float](repeating: 0, count: items[i].count))
                normalized.append(items[i])
                alive.append(true)
                add(items[i], to: sums.count - 1)
                result[i] = sums.count - 1
            } else if let k = best, live >= config.maxSpeakers, sim >= config.floor {
                result[i] = k
            }
        }
        return result
    }

    /// Merges clusters whose centroids became one voice (similarity ≥ `merge`) into the older one;
    /// returns (from, into) pairs.
    public mutating func mergeSimilar() -> [(from: Int, into: Int)] {
        var merged: [(Int, Int)] = []
        for j in sums.indices where alive[j] {
            for i in 0..<j where alive[i] && Self.dot(normalized[i], normalized[j]) >= config.merge {
                add(sums[j], to: i)
                alive[j] = false
                merged.append((j, i))
                break
            }
        }
        return merged
    }

    static func dot(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).reduce(0) { $0 + $1.0 * $1.1 } }

    private mutating func add(_ e: [Float], to k: Int) {
        for d in 0..<e.count { sums[k][d] += e[d] }
        normalized[k] = Self.normalize(sums[k])
    }
}

// MARK: - Embedding labeller (pyannote segmentation + WeSpeaker embeddings, online clustering)

/// Every `hop` seconds the last 10 s are analysed: either pyannote segmentation finds up to 3 local speakers
/// (`.segmentation`, speaker changes without a pause are found) or the VAD speech of the last `vadWindow`
/// seconds is one local speaker (`.vad`). Each local speaker gets a WeSpeaker embedding (masked pooling over
/// the 10 s context, overlap excluded), local speakers are matched to running centroids, and the mapped activity
/// is averaged on a 100 ms grid over all windows that saw it. A grid frame is final `latency` seconds after it
/// was heard, then `SpeakerTurnSmoother` confirms turns.
public final class EmbeddingLabeller: LiveSpeakerLabeller, @unchecked Sendable {
    public enum Segmenter: Sendable {
        case segmentation
        case vad(any VoiceActivityDetector, window: Double)
    }

    public struct Config: Sendable {
        public var hop: Double = 0.5
        public var latency: Double = 1.0
        /// Seconds of (clean) speech a local speaker needs in the window to be matched at all / to open a speaker /
        /// to update its centroid.
        public var minSpeech: Double = 1.0
        public var minNewSpeech: Double = 2.0
        public var minUpdateSpeech: Double = 2.0
        public var clusters = OnlineSpeakerClusters.Config()
        public var smoothing = SpeakerTurnSmoother.Config(minTurn: 0.5)

        public init() {}
    }

    static let rate = 16_000.0, grid = 0.1
    static let debug = ProcessInfo.processInfo.environment["SOROKA_LABELLER_DEBUG"] != nil

    let model: PyannoteDiarizer
    let segmenter: Segmenter
    public let config: Config
    private var clusters: OnlineSpeakerClusters
    private var smoother: SpeakerTurnSmoother
    /// Recent audio (≥ the last 10 s once available); trimmed when it grows past two windows.
    private var audio: [Float] = []
    private var fed = 0
    private var sinceHop = 0
    /// Grid accumulators from `gridBase` on: summed mapped activity per speaker and number of contributing windows.
    private var gridBase = 0
    private var gridSum: [[Float]] = []
    private var gridCount: [Float] = []
    /// VAD state (`.vad`): speech probability per VAD frame, carry-over samples.
    private var vadCarry: [Float] = []
    private var vadProbs: [Float] = []
    /// Spans released by a merge, returned with the next feed.
    private var held: [SpeakerSpan] = []
    /// Cluster → display index (0, 1, … in order of first emitted label).
    private var order: [Int: Int] = [:]

    public init(model: PyannoteDiarizer, segmenter: Segmenter = .segmentation, config: Config = Config()) {
        self.model = model
        self.segmenter = segmenter
        self.config = config
        clusters = OnlineSpeakerClusters(config: config.clusters)
        smoother = SpeakerTurnSmoother(step: Self.grid, config: config.smoothing)
    }

    public var speakerCount: Int { clusters.live }

    public func feed(_ samples16k: [Float]) async throws -> LiveSpeakerLabels {
        var spans: [SpeakerSpan] = []
        let hop = Int(config.hop * Self.rate)
        var rest = samples16k[...]
        while !rest.isEmpty {
            let take = min(hop - sinceHop, rest.count)
            let piece = Array(rest.prefix(take))
            rest = rest.dropFirst(take)
            audio += piece
            if audio.count > 2 * PyannoteDiarizer.windowSamples { audio.removeFirst(audio.count - PyannoteDiarizer.windowSamples) }
            fed += take
            sinceHop += take
            if case .vad(let vad, _) = segmenter { try await runVAD(piece, vad) }
            if sinceHop == hop {
                sinceHop = 0
                try await analyze()
                spans += held
                held = []
                spans += finalize(upTo: Double(fed) / Self.rate - config.latency)
            }
        }
        return LiveSpeakerLabels(spans: display(spans), decidedUntil: smoother.decidedUntil)
    }

    private func display(_ spans: [SpeakerSpan]) -> [SpeakerSpan] {
        spans.map { span in
            var s = span
            if order[span.speaker] == nil { order[span.speaker] = order.count }
            s.speaker = order[span.speaker]!
            return s
        }
    }

    public func finish() async throws -> LiveSpeakerLabels {
        if sinceHop > 0 {
            sinceHop = 0
            try await analyze()
        }
        var spans = held + finalize(upTo: Double(fed) / Self.rate)
        held = []
        spans += smoother.finish()
        return LiveSpeakerLabels(spans: display(spans), decidedUntil: .infinity)
    }

    private func runVAD(_ samples: [Float], _ vad: any VoiceActivityDetector) async throws {
        vadCarry += samples
        let n = vad.frameSize
        while vadCarry.count >= n {
            vadProbs.append(try await vad.speechProbability(Array(vadCarry.prefix(n))))
            vadCarry.removeFirst(n)
        }
    }

    /// One window: local speakers → embeddings → clusters → grid accumulation.
    private func analyze() async throws {
        let started = Timestamp.now()
        let W = PyannoteDiarizer.windowSamples
        let window = audio.count >= W ? Array(audio.suffix(W)) : [Float](repeating: 0, count: W - audio.count) + audio
        let F = PyannoteDiarizer.windowFrames
        let windowStart = Double(fed) / Self.rate - Double(PyannoteDiarizer.windowSamples) / Self.rate
        let frameSeconds = 10.0 / Double(F)
        var local: [[Float]]  // [k][F]
        switch segmenter {
        case .segmentation:
            let binary = try await model.segmentWindow(window)
            local = (0..<PyannoteDiarizer.maxLocalSpeakers).map { k in binary.map { $0[k] } }
            // Frames before the stream started are padding.
            for f in 0..<F where windowStart + model.frameCenter(f) < 0 { for k in local.indices { local[k][f] = 0 } }
        case .vad(let vad, let seconds):
            let vadStep = Double(vad.frameSize) / Self.rate
            var mask = [Float](repeating: 0, count: F)
            for f in 0..<F {
                let t = windowStart + model.frameCenter(f)
                guard t >= 0, t >= Double(fed) / Self.rate - seconds else { continue }
                let i = Int(t / vadStep)
                if i < vadProbs.count, vadProbs[i] > 0.5 { mask[f] = 1 }
            }
            local = [mask]
        }
        let overlap = (0..<F).map { f in local.reduce(Float(0)) { $0 + $1[f] } > 1 }
        let speech = local.map { m in Double(m.reduce(0, +)) * frameSeconds }
        let active = local.indices.filter { speech[$0] >= config.minSpeech }
        var mapped: [Int: Int] = [:]  // local → global
        if !active.isEmpty {
            // Embeddings on clean (non-overlapped) frames when there are enough of them.
            let masks = active.map { k -> [Float] in
                let clean = (0..<F).map { overlap[$0] ? 0 : local[k][$0] }
                return Double(clean.reduce(0, +)) * frameSeconds >= config.minSpeech ? clean : local[k]
            }
            let embeddings = try await model.embedWindow(window, masks: masks)
            let usable = active.indices.filter { embeddings[$0] != nil }
            let cleanSpeech = usable.map { Double(masks[$0].reduce(0, +)) * frameSeconds }
            // A VAD window holds at most `window` seconds of speech.
            var minNew = config.minNewSpeech, minUpdate = config.minUpdateSpeech
            if case .vad(_, let seconds) = segmenter { minNew = min(minNew, 0.6 * seconds); minUpdate = min(minUpdate, 0.6 * seconds) }
            let assigned = clusters.assign(usable.map { embeddings[$0]! }, weight: cleanSpeech,
                                           canCreate: cleanSpeech.map { $0 >= minNew },
                                           update: cleanSpeech.map { $0 >= minUpdate })
            for (j, i) in usable.enumerated() { if let g = assigned[j] { mapped[active[i]] = g } }
            for merge in clusters.mergeSimilar() {
                for k in mapped.keys where mapped[k] == merge.from { mapped[k] = merge.into }
                for g in gridSum.indices where gridSum[g].count > merge.from {
                    if gridSum[g].count <= merge.into { gridSum[g] += [Float](repeating: 0, count: merge.into + 1 - gridSum[g].count) }
                    gridSum[g][merge.into] += gridSum[g][merge.from]
                    gridSum[g][merge.from] = 0
                }
                held += smoother.rename(merge.from, to: merge.into)
                if Self.debug { print("merge \(merge.from) → \(merge.into)") }
            }
            if Self.debug {
                let normalized = usable.map { OnlineSpeakerClusters.normalize(embeddings[$0]!) }
                let sims = normalized.map { e in (0..<clusters.count).map { String(format: "%.2f", clusters.similarity(e, $0)) }.joined(separator: ",") }
                let pair = normalized.count > 1 ? String(format: " pair %.2f", zip(normalized[0], normalized[1]).reduce(0) { $0 + $1.0 * $1.1 }) : ""
                print(String(format: "t=%.1f", Double(fed) / Self.rate), zip(cleanSpeech, zip(sims, assigned)).map { "[\(String(format: "%.1f", $0.0))s \($0.1.0) → \($0.1.1.map(String.init) ?? "-")]" }.joined(separator: " ") + pair)
            }
        }
        // Accumulate mapped activity on the 100 ms grid. A frame where an unmatched local speaker talks abstains.
        let gridStart = max(gridBase, Int(((windowStart) / Self.grid).rounded(.up)))
        let gridEnd = Int((Double(fed) / Self.rate / Self.grid).rounded(.down))
        guard gridEnd > gridStart else { return }
        ensureGrid(gridEnd)
        for g in gridStart..<gridEnd {
            let t = (Double(g) + 0.5) * Self.grid - windowStart
            let f = min(max(Int(((t - model.frameCenter(0)) / frameSeconds).rounded()), 0), F - 1)
            let unmatched = local.indices.contains { local[$0][f] > 0 && mapped[$0] == nil }
            // In VAD mode only the last `window` seconds were analysed.
            if case .vad(_, let seconds) = segmenter, t + windowStart < Double(fed) / Self.rate - seconds { continue }
            guard !unmatched else { continue }
            gridCount[g - gridBase] += 1
            for (k, speaker) in mapped where local[k][f] > 0 {
                if gridSum[g - gridBase].count <= speaker {
                    gridSum[g - gridBase] += [Float](repeating: 0, count: speaker + 1 - gridSum[g - gridBase].count)
                }
                gridSum[g - gridBase][speaker] += 1
            }
        }
        PerfRecorder.shared.record("live.labeller_window_ms", started.milliseconds(to: .now()))
    }

    private func ensureGrid(_ end: Int) {
        while gridBase + gridSum.count < end {
            gridSum.append([])
            gridCount.append(0)
        }
    }

    /// Grid frames ending before `time` are averaged and handed to the smoother.
    private func finalize(upTo time: Double) -> [SpeakerSpan] {
        var spans: [SpeakerSpan] = []
        let end = Int((time / Self.grid).rounded(.down))
        ensureGrid(end)
        while gridBase < end {
            let sum = gridSum.removeFirst(), count = gridCount.removeFirst()
            gridBase += 1
            let scores = (0..<max(clusters.count, 1)).map { k in count > 0 && k < sum.count ? sum[k] / count : 0 }
            spans += smoother.push(scores)
        }
        return spans
    }
}
