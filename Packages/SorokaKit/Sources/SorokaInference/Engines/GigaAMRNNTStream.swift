import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// A recognized word with call-relative times (seconds): `start` = frame of its first token, `end` = after its last.
public struct StreamWord: Sendable, Equatable {
    public var text: String
    public var start: Double
    public var end: Double
    /// Lowest posterior of the word's tokens (punctuation included); nil when the decoder did not report it.
    public var confidence: Float?

    public init(text: String, start: Double, end: Double, confidence: Float? = nil) {
        self.text = text
        self.start = start
        self.end = end
        self.confidence = confidence
    }
}

/// Result of one `push`: words committed by it (never rewritten later) and the current volatile tail
/// (replaces the previous tail).
public struct StreamUpdate: Sendable {
    public var committed: [StreamWord] = []
    public var volatile: [StreamWord] = []
    public var committedText: String { committed.map(\.text).joined(separator: " ") }
    public var volatileText: String { volatile.map(\.text).joined(separator: " ") }
}

extension GigaAMRNNTEngine {
    /// Buffered streaming for live captions (GigaAM has no streaming mode, but its ANE encoder is ~6 ms per 5 s
    /// bucket): see `Stream`. Call `prepare()` first.
    public func makeStream(hop: Double = 0.32, vad: any VoiceActivityDetector = EnergyVAD()) -> Stream {
        Stream(engine: self, hop: hop, vad: vad)
    }

    /// One live stream. Every `hop` seconds the encoder re-runs on the window (the audio since the commit boundary
    /// plus up to `leftContext` before it) and the window is decoded greedily (contextual biasing applies). A word is
    /// committed when two consecutive hypotheses agree on it (LocalAgreement-2) and at least `rightContext` of audio
    /// follows it; the rest is the volatile tail. At a VAD pause ≥ `minPause` the segment is decoded once more and
    /// committed whole. Uncommitted audio is capped at `maxWindow` − 1 s (then all but the last word are
    /// committed). Silence before speech is not encoded.
    public final class Stream: @unchecked Sendable {
        let engine: GigaAMRNNTEngine
        let vad: any VoiceActivityDetector
        let hopSamples: Int
        /// Window cap (seconds, left context included); ≤ 9.9 s keeps every hop in the 5/10 s encoder buckets.
        public var maxWindow: Double = 9.9
        /// Committed audio kept before the boundary as encoder context.
        public var leftContext: Double = 9
        /// A word is committed only once this much audio follows it.
        public var rightContext: Double = 0.8
        /// Pause (seconds) that commits the window.
        public var minPause: Double = 0.4
        /// Audio kept before the first speech frame after a pause.
        public var preRoll: Double = 0.5

        /// Window audio; `audio[0]` is absolute sample `windowStart`.
        private var audio: [Float] = []
        private var windowStart = 0
        /// Everything before this absolute sample is committed.
        private var boundary = 0
        private var total = 0
        private var vadPosition = 0
        private var sinceHop = 0
        private var speech = false
        private var silenceRun = 0
        /// Quiet inputs (far-field, −50 dBFS speech) are lifted for the VAD only; shared with `CallTranscriber`.
        public var normalizeVADInput = true
        private var normalizer = VADInputNormalizer()
        /// Previous hypothesis' words after the boundary.
        private var previous: [String] = []
        public private(set) var committed: [StreamWord] = []
        public private(set) var volatile: [StreamWord] = []
        public var text: String { committed.map(\.text).joined(separator: " ") }

        init(engine: GigaAMRNNTEngine, hop: Double, vad: any VoiceActivityDetector) {
            self.engine = engine
            self.vad = vad
            hopSamples = max(160, Int(hop * 16_000))
        }

        /// Appends 16 kHz audio; runs at most one hop per call (a lagging caller skips hops instead of queueing them).
        public func push(_ samples: [Float]) async throws -> StreamUpdate {
            var update = StreamUpdate()
            audio += samples
            total += samples.count
            sinceHop += samples.count
            let frame = vad.frameSize
            while vadPosition + frame <= total {
                let from = vadPosition - windowStart
                var window = Array(audio[from..<from + frame])
                if normalizeVADInput { window = normalizer.process(window) }
                let p = try await vad.speechProbability(window)
                vadPosition += frame
                if p >= 0.5 {
                    if !speech { boundary = max(boundary, vadPosition - frame - Int(preRoll * 16_000)) }
                    speech = true
                    silenceRun = 0
                } else {
                    silenceRun += frame
                    if speech, silenceRun >= Int(minPause * 16_000) {
                        update.committed += try await commitWindow(until: vadPosition - silenceRun / 2)
                    }
                }
            }
            if !speech { boundary = max(boundary, total - Int(preRoll * 16_000)) }
            trim()
            if sinceHop >= hopSamples {
                sinceHop = 0
                if speech { update.committed += try await hop() }
            }
            update.volatile = volatile
            return update
        }

        /// Commits everything left (end of the call).
        public func finish() async throws -> StreamUpdate {
            var update = StreamUpdate()
            if speech { update.committed = try await commitWindow(until: total) }
            return update
        }

        /// Keeps at most `leftContext` before the boundary and at most `maxWindow` in total.
        private func trim() {
            let keepFrom = max(boundary - Int(leftContext * 16_000), total - Int(maxWindow * 16_000))
            let drop = min(keepFrom - windowStart, audio.count)
            guard drop > 0 else { return }
            audio.removeFirst(drop)
            windowStart += drop
        }

        /// Words of the window up to absolute sample `end` that lie after the boundary.
        private func hypothesis(until end: Int) async throws -> [StreamWord] {
            let start = Timestamp.now()
            let length = max(0, min(end - windowStart, audio.count))
            guard let result = try await engine.recognize(Array(audio[..<length])) else { return [] }
            PerfRecorder.shared.record("live.encoder_ms[\(engine.descriptor.variantKey)]", result.encoderMs)
            PerfRecorder.shared.record("live.decode_ms[\(engine.descriptor.variantKey)]", result.decodeMs)
            PerfRecorder.shared.record("live.window_ms[\(engine.descriptor.variantKey)]", start.milliseconds(to: .now()))
            let words = engine.words(result.tokens, frames: result.frames, offset: windowStart)
            // Skip what is already committed: anchor on the last committed word re-recognized near its old position
            // (emission frames jitter between windows), else drop words whose middle lies before the boundary.
            if let last = committed.last, last.end > Double(windowStart) / 16_000 {
                let key = Self.key(last.text)
                let anchor = words.indices.filter { Self.key(words[$0].text) == key && abs(words[$0].end - last.end) < 0.4 }
                    .min { abs(words[$0].end - last.end) < abs(words[$1].end - last.end) }
                if let anchor { return Array(words[(anchor + 1)...]) }
            }
            let limit = Double(boundary) / 16_000
            return Array(words.drop { ($0.start + $0.end) / 2 < limit })
        }

        /// Word without case and punctuation ("Здесь." ≈ "здесь").
        static func key(_ word: String) -> String { word.lowercased().filter { $0.isLetter || $0.isNumber } }

        private func hop() async throws -> [StreamWord] {
            let start = Timestamp.now()
            let words = try await hypothesis(until: total)
            let ready = Double(total) / 16_000 - rightContext
            var agreed = 0
            while agreed < words.count, agreed < previous.count, words[agreed].text == previous[agreed],
                  words[agreed].end <= ready { agreed += 1 }
            let full = Double(total - boundary) / 16_000 >= maxWindow - 1
            if full, agreed == 0, words.count > 1 { agreed = words.count - 1 } // nothing agreed in a full window
            let newly = Array(words.prefix(agreed))
            commit(newly)
            previous = words.dropFirst(agreed).map(\.text)
            volatile = Array(words.dropFirst(agreed))
            if full, newly.isEmpty {
                boundary = total // nothing recognizable in a full window
                previous = []
                volatile = []
            }
            PerfRecorder.shared.record("live.hop_ms[\(engine.descriptor.variantKey)]", start.milliseconds(to: .now()))
            return newly
        }

        private func commit(_ words: [StreamWord]) {
            guard let last = words.last else { return }
            committed += words
            // Boundary in the middle of the last token's frame.
            boundary = max(boundary, Int((last.end - 0.02) * 16_000))
        }

        /// Decodes the window up to absolute sample `end` once more and commits its uncommitted words.
        private func commitWindow(until end: Int) async throws -> [StreamWord] {
            let newly = try await hypothesis(until: end)
            committed += newly
            boundary = max(boundary, end)
            previous = []
            volatile = []
            speech = false
            silenceRun = 0
            return newly
        }
    }

    /// Offline pass over ≤ 30 s with word times (seconds from the first sample): pseudo-alignment for latency benches.
    /// `offsetSamples` shifts the times (aligning one segment of a longer recording).
    public func alignWords(_ samples: [Float], offsetSamples: Int = 0) async throws -> [StreamWord] {
        guard let result = try await recognize(Array(samples.prefix(30 * 16_000))) else { return [] }
        return words(result.tokens, frames: result.frames, offset: offsetSamples)
    }

    /// Groups pieces into words ("▁" starts a word); times from the emission frames (40 ms) + `offset` samples.
    /// `confidences` (per token, optional): a word's confidence is the lowest of its tokens'.
    func words(_ tokens: [Int], frames: [Int], offset: Int, confidences: [Float] = []) -> [StreamWord] {
        let frameSeconds = 0.04, base = Double(offset) / 16_000
        var words: [StreamWord] = []
        for (i, (token, frame)) in zip(tokens, frames).enumerated() where token > 0 && token < pieces.count {
            let piece = pieces[token]
            let time = base + Double(frame) * frameSeconds
            let body = piece.replacingOccurrences(of: "▁", with: "")
            let confidence = i < confidences.count ? confidences[i] : nil
            if piece.hasPrefix("▁") || words.isEmpty {
                words.append(StreamWord(text: body, start: time, end: time + frameSeconds, confidence: confidence))
            } else {
                words[words.count - 1].text += body
                words[words.count - 1].end = time + frameSeconds
                if let confidence { words[words.count - 1].confidence = min(words[words.count - 1].confidence ?? 1, confidence) }
            }
        }
        return words.filter { !$0.text.isEmpty }
    }
}
