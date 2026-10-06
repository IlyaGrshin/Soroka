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

    public init(spans: [SpeakerSpan] = [], decidedUntil: Double = 0) {
        self.spans = spans
        self.decidedUntil = decidedUntil
    }
}

/// Live speaker labelling for captions: 16 kHz audio in, confirmed speaker spans out (≈ 1–1.5 s behind).
public protocol LiveSpeakerLabeller: AnyObject, Sendable {
    func feed(_ samples16k: [Float]) async throws -> LiveSpeakerLabels
    func finish() async throws -> LiveSpeakerLabels
}

/// One diarized turn (post-call pass): [start, end) seconds, speaker cluster index.
public struct SpeakerTurn: Sendable, Hashable {
    public var start: Double
    public var end: Double
    public var speaker: Int

    public init(start: Double, end: Double, speaker: Int) {
        self.start = start
        self.end = end
        self.speaker = speaker
    }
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
