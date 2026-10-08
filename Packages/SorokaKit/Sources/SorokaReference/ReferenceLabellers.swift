import Accelerate
import CoreAI
import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

// Bench-only live labellers (not linked into the app): LS-EEND and pyannote embeddings, superseded by
// Nemotron 3 Diarization (`NemotronLabeller`). Kept for historical comparisons (`soroka-bench live-diarize`).

// MARK: - LS-EEND

/// LS-EEND frames (100 ms) → smoothed spans. `minTurn: 0` reproduces the old per-frame argmax behaviour.
@available(macOS 27, *)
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
@available(macOS 27, *)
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
