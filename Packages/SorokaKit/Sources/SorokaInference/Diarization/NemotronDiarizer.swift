import Accelerate
import CoreAI
import Foundation
import SorokaCore
import SorokaMetrics

/// NVIDIA Nemotron 3 Diarization (OpenMDW-1.1; streaming Sortformer, RoPE Transformer, up to 8 speakers ordered by
/// first arrival) on Core AI. Port of `Tools/convert/nemotron_diar/stream.py` (itself equal to NeMo: max|Δp| 2e-9 in
/// fp32): NeMo log-mel (128, pre-emphasis, no normalization) → 8-frame stacking + projection (CPU) → one static-shape
/// model step per chunk on the sequence [speaker cache | FIFO | chunk | right context] → Arrival-Order Speaker Cache
/// bookkeeping (FIFO pops, score-based cache compression) in Swift.
///
/// The step asset fixes the streaming config by its static length N = cache + fifo + chunk + rc
/// (`nemotron_diar_low_*`: 264 + 264 + 9 + 4, 1.04 s input latency; `nemotron_diar_very_low_*`: 264 + 264 + 6 + 2, 0.64 s; `nemotron_diar_offline_*`: 264 + 40 + 340 + 40).
/// Output: speaker probabilities per 10 ms frame, 8 slots.
public final class NemotronDiarizer: @unchecked Sendable {
    public struct Config: Sendable, Equatable {
        public var cacheLength, fifoLength, chunkLength, rightContext, updatePeriod: Int
        public var staticFrames: Int { cacheLength + fifoLength + chunkLength + rightContext }
        /// Audio needed beyond a frame before its probabilities are final (chunk + right context), excluding compute.
        public var latencySeconds: Double { Double(chunkLength + rightContext) * 0.08 }

        public static let offline = Self(cacheLength: 264, fifoLength: 40, chunkLength: 340, rightContext: 40, updatePeriod: 300)
        public static let low = Self(cacheLength: 264, fifoLength: 264, chunkLength: 9, rightContext: 4, updatePeriod: 222)
        public static let veryLow = Self(cacheLength: 264, fifoLength: 264, chunkLength: 6, rightContext: 2, updatePeriod: 222)
        public static let ultraLow = Self(cacheLength: 264, fifoLength: 264, chunkLength: 3, rightContext: 1, updatePeriod: 222)
        public static let all: [Self] = [.offline, .low, .veryLow, .ultraLow]
    }

    static let speakers = 8, dModel = 512, mels = 128, sub = 8, hop = 160, nFFT = 512, win = 400, bins = 257
    static let preemphasis: Float = 0.97, logGuard = Float(pow(2.0, -24.0))

    public let config: Config
    let runner: CoreAIRunner
    let window: [Float]      // [512], Hann(400) from the checkpoint, centered
    let melFilters: [Float]  // [128 × 257]
    let preEncode: [Float]   // [512 × 1024] (row-major, no bias)
    let silence: [Float]     // [512]

    /// - Parameters:
    ///   - directory: folder with the step asset and `window.f32`, `mel_filters.f32`, `pre_encode.f32`, `silence.f32`.
    ///   - computeUnit: the step is ANE-friendly (static shapes, channels-first layout): ~21 ms per step on M4 (fp16).
    public init(directory: URL, file: String = "nemotron_diar_low_fp16.aimodel",
                computeUnit: ComputeUnitKind? = .neuralEngine) async throws {
        let runner = try await CoreAIRunner(url: directory.appending(path: file), computeUnit: computeUnit)
        guard let n = runner.inputShape("mask")?.last, let config = Config.all.first(where: { $0.staticFrames == n }) else {
            throw SorokaError.invalidModel("\(file): unknown static length \(String(describing: runner.inputShape("mask")))")
        }
        self.runner = runner
        self.config = config
        let w = try LogMelFrontend.readFloats(directory.appending(path: "window.f32"))
        var padded = [Float](repeating: 0, count: Self.nFFT)
        padded.replaceSubrange((Self.nFFT - Self.win) / 2..<(Self.nFFT - Self.win) / 2 + Self.win, with: w)
        window = padded
        melFilters = try LogMelFrontend.readFloats(directory.appending(path: "mel_filters.f32"))
        preEncode = try LogMelFrontend.readFloats(directory.appending(path: "pre_encode.f32"))
        silence = try LogMelFrontend.readFloats(directory.appending(path: "silence.f32"))
        guard w.count == Self.win, melFilters.count == Self.mels * Self.bins,
              preEncode.count == Self.dModel * Self.sub * Self.mels, silence.count == Self.dModel else {
            throw SorokaError.invalidModel("nemotron_diar: front-end constants have unexpected sizes")
        }
    }

    /// - Parameter retainActivity: keep every 10 ms frame in `Stream.activity` (offline use); live captions pass `false`.
    public func makeStream(retainActivity: Bool = true) throws -> Stream {
        try Stream(model: self, retainActivity: retainActivity)
    }

    /// Offline convenience: streams the whole recording, then converts probabilities into turns.
    /// - Parameter bridge: merge same-speaker segments separated by less than this many seconds (0 = NeMo default).
    public func diarize(_ audio16k: [Float], bridge: Double = 0) async throws -> [SpeakerTurn] {
        let stream = try makeStream()
        _ = try await stream.feed(audio16k)
        _ = try await stream.finish()
        return Self.turns(stream.activity, bridge: bridge)
    }

    /// Speaker slot active in most of `frames` (> threshold), e.g. over the 72 frames one live step returns; nil = silence.
    public static func dominantSpeaker(_ frames: [[Float]], threshold: Float = 0.5) -> Int? {
        guard let slots = frames.first?.count else { return nil }
        var counts = [Int](repeating: 0, count: slots)
        for f in frames { for s in 0..<slots where f[s] > threshold { counts[s] += 1 } }
        guard let best = counts.indices.max(by: { counts[$0] < counts[$1] }), counts[best] > 0 else { return nil }
        return best
    }

    /// 10 ms speaker probabilities → turns: threshold 0.5 per speaker slot (NeMo's default post-processing),
    /// optionally bridging short pauses of the same speaker.
    public static func turns(_ probs: [[Float]], threshold: Float = 0.5, bridge: Double = 0,
                             frame: Double = 0.01) -> [SpeakerTurn] {
        guard let slots = probs.first?.count else { return [] }
        var out: [SpeakerTurn] = []
        for s in 0..<slots {
            var segments: [SpeakerTurn] = []
            var start: Int?
            for t in 0...probs.count {
                let on = t < probs.count && probs[t][s] > threshold
                if on, start == nil { start = t }
                if !on, let b = start {
                    let turn = SpeakerTurn(start: Double(b) * frame, end: Double(t) * frame, speaker: s)
                    if let last = segments.last, turn.start - last.end < bridge {
                        segments[segments.count - 1].end = turn.end
                    } else {
                        segments.append(turn)
                    }
                    start = nil
                }
            }
            out += segments
        }
        return out.sorted { $0.start < $1.start }
    }

    /// Like `turns`, but without overlap: a frame belongs to its most probable speaker above `threshold`
    /// (for recognizing each stretch of audio once, e.g. the post-call pass).
    public static func exclusiveTurns(_ probs: [[Float]], threshold: Float = 0.5, bridge: Double = 0,
                                      frame: Double = 0.01) -> [SpeakerTurn] {
        var out: [SpeakerTurn] = []
        var current: (speaker: Int, start: Int)?
        for t in 0...probs.count {
            var best: Int?
            if t < probs.count {
                let p = probs[t]
                if let i = p.indices.max(by: { p[$0] < p[$1] }), p[i] > threshold { best = i }
            }
            if best == current?.speaker { continue }
            if let c = current {
                let turn = SpeakerTurn(start: Double(c.start) * frame, end: Double(t) * frame, speaker: c.speaker)
                // Bridge a short pause of the same speaker (the last turn of this speaker, nothing else since).
                if let last = out.last, last.speaker == turn.speaker, turn.start - last.end < bridge {
                    out[out.count - 1].end = turn.end
                } else {
                    out.append(turn)
                }
            }
            current = best.map { ($0, t) }
        }
        return out
    }

    // MARK: - Speaker cache (AOSC + FIFO), port of NeMo `SortformerModules.streaming_update` / `_compress_spkcache`

    struct SpeakerCache {
        let config: Config
        let silence: [Float]
        let minPositive, strongBoosted, weakBoosted: Int
        static let threshold = 0.25, latestBoost = 0.05, silenceFrames = 1
        var cache: [Float] = []        // [nc × 512]
        var cacheProbs: [Float] = []   // [nc × 8]
        var fifo: [Float] = []         // [nf × 512]
        var compressed = false
        var cacheCount: Int { cache.count / NemotronDiarizer.dModel }
        var fifoCount: Int { fifo.count / NemotronDiarizer.dModel }

        init(config: Config, silence: [Float]) {
            self.config = config
            self.silence = silence
            let budget = config.cacheLength / NemotronDiarizer.speakers - Self.silenceFrames
            minPositive = Int((Double(budget) * 0.5).rounded(.down))
            strongBoosted = Int((Double(budget) * 0.75).rounded(.down))
            weakBoosted = Int((Double(budget) * 1.5).rounded(.down))
        }

        /// - Parameters:
        ///   - sequence: the step input [cache | fifo | chunk | rc] (valid frames only), [L × 512].
        ///   - probs: encoder-rate probabilities of the step (8 × 10 ms averaged), [L × 8], zero beyond `valid`.
        mutating func update(sequence: [Float], probs: [Float], chunkFrames: Int) {
            let d = NemotronDiarizer.dModel, s = NemotronDiarizer.speakers
            let nc = cacheCount, nf = fifoCount
            let start = (nc + nf) * d
            var newFifo = fifo + sequence[start..<start + chunkFrames * d]
            let n = newFifo.count / d
            guard n > config.fifoLength else { fifo = newFifo; return }
            let popped = min(max(config.updatePeriod, n - config.fifoLength), n)
            let fifoProbs = probs[nc * s..<(nc + n) * s]
            let stored = compressed ? Array(cacheProbs[0..<nc * s]) : Array(probs[0..<nc * s])
            var newCache = cache + newFifo[0..<popped * d]
            var newCacheProbs = stored + fifoProbs.prefix(popped * s)
            newFifo.removeFirst(popped * d)
            if newCache.count / d > config.cacheLength {
                (newCache, newCacheProbs) = compress(embeds: newCache, probs: newCacheProbs)
                compressed = true
            }
            cache = newCache
            cacheProbs = newCacheProbs
            fifo = newFifo
        }

        /// Indices of the k largest values; ties → lower index first (same rule as stream.py).
        static func topK(_ v: [Double], _ k: Int) -> [Int] {
            Array(v.indices.sorted { v[$0] > v[$1] || (v[$0] == v[$1] && $0 < $1) }.prefix(k))
        }

        func compress(embeds: [Float], probs: [Float]) -> ([Float], [Float]) {
            let d = NemotronDiarizer.dModel, s = NemotronDiarizer.speakers
            let f = probs.count / s
            // scores[j][t] (speaker-major, like NeMo's flatten of scores.permute(0, 2, 1))
            var scores = [[Double]](repeating: [Double](repeating: -.infinity, count: f), count: s)
            var positives = [Int](repeating: 0, count: s)
            for t in 0..<f {
                var sumComplement = 0.0
                var lp = [Double](repeating: 0, count: s), lc = lp
                for j in 0..<s {
                    let p = Double(probs[t * s + j])
                    lp[j] = log(max(p, Self.threshold))
                    lc[j] = log(max(1 - p, Self.threshold))
                    sumComplement += lc[j]
                }
                for j in 0..<s where Double(probs[t * s + j]) > 0.5 {
                    let v = lp[j] - lc[j] + sumComplement - log(0.5)
                    scores[j][t] = v
                    if v > 0 { positives[j] += 1 }
                }
            }
            for j in 0..<s where positives[j] >= minPositive {
                for t in 0..<f where scores[j][t] <= 0 { scores[j][t] = -.infinity }  // overlap frames out
            }
            for j in 0..<s {
                for t in config.cacheLength..<max(f, config.cacheLength) { scores[j][t] += Self.latestBoost }
                for (k, boost) in [(strongBoosted, -2 * log(0.5)), (weakBoosted, -log(0.5))] {
                    for t in Self.topK(scores[j], k) { scores[j][t] += boost }
                }
            }
            let fs = f + Self.silenceFrames
            var flat = [Double](repeating: 0, count: fs * s)
            for j in 0..<s {
                for t in 0..<fs { flat[j * fs + t] = t < f ? scores[j][t] : .infinity }
            }
            let sentinel = fs * s
            let picked = Self.topK(flat, config.cacheLength).map { flat[$0] == -.infinity ? sentinel : $0 }.sorted()
            var outEmbeds = [Float](), outProbs = [Float]()
            outEmbeds.reserveCapacity(config.cacheLength * d)
            outProbs.reserveCapacity(config.cacheLength * s)
            for index in picked {
                let frame = index == sentinel ? f : min(index % fs, f)
                if frame == f {
                    outEmbeds += silence
                    outProbs += [Float](repeating: 0, count: s)
                } else {
                    outEmbeds += embeds[frame * d..<(frame + 1) * d]
                    outProbs += probs[frame * s..<(frame + 1) * s]
                }
            }
            return (outEmbeds, outProbs)
        }
    }

    // MARK: - Stream

    /// Incremental session: `feed` 16 kHz audio, get 10 ms speaker probabilities [frame][8] as soon as they are final
    /// (after chunk + right context, 1.04 s for the low-latency asset, plus compute).
    public final class Stream: @unchecked Sendable {
        let model: NemotronDiarizer
        private var audio: [Float] = Array(repeating: 0, count: NemotronDiarizer.nFFT / 2) // pre-emphasized, center pad
        private var lastSample: Float?
        private var realSamples = 0
        private var melCount = 0
        private var pendingMel: [Float] = []   // mel frames not yet stacked (< 8 × 128)
        private var embeds: [Float] = []       // pre-encoded frames [T × 512]
        private var nextChunk = 0              // encoder frame index of the next chunk start
        private var cache: SpeakerCache
        private var finished = false
        private let dft: vDSP.DiscreteFourierTransform<Float>
        /// All speaker probabilities so far, per 10 ms frame.
        public private(set) var activity: [[Float]] = []
        public private(set) var steps = 0

        private let retainActivity: Bool

        init(model: NemotronDiarizer, retainActivity: Bool) throws {
            self.model = model
            self.retainActivity = retainActivity
            cache = SpeakerCache(config: model.config, silence: model.silence)
            dft = try vDSP.DiscreteFourierTransform(previous: nil, count: NemotronDiarizer.nFFT, direction: .forward,
                                                    transformType: .complexComplex, ofType: Float.self)
        }

        public var config: Config { model.config }

        public func feed(_ samples16k: [Float]) async throws -> [[Float]] {
            guard !finished else { return [] }
            audio.reserveCapacity(audio.count + samples16k.count)
            for x in samples16k {
                audio.append(lastSample.map { x - NemotronDiarizer.preemphasis * $0 } ?? x)
                lastSample = x
            }
            realSamples += samples16k.count
            computeMel(final: false)
            return try await runSteps(final: false)
        }

        /// Flushes the last partial chunk (no right context).
        public func finish() async throws -> [[Float]] {
            guard !finished else { return [] }
            finished = true
            audio += [Float](repeating: 0, count: NemotronDiarizer.nFFT / 2)
            computeMel(final: true)
            if !pendingMel.isEmpty {  // zero-pad the last group (NeMo pads features with 0)
                pendingMel += [Float](repeating: 0, count: NemotronDiarizer.sub * NemotronDiarizer.mels - pendingMel.count)
                stackPending()
            }
            return try await runSteps(final: true)
        }

        private func computeMel(final: Bool) {
            let n = NemotronDiarizer.nFFT, hop = NemotronDiarizer.hop, bins = NemotronDiarizer.bins
            let total = final ? realSamples / hop : Int.max   // NeMo keeps N // 160 frames
            let zeros = [Float](repeating: 0, count: n)
            var re = zeros, im = zeros, frame = zeros
            var power = [Float](repeating: 0, count: bins)
            var mel = [Float](repeating: 0, count: NemotronDiarizer.mels)
            while consumedFrames + melCount < total, melCount * hop + n <= audio.count {
                let start = melCount * hop
                audio.withUnsafeBufferPointer { a in
                    vDSP.multiply(UnsafeBufferPointer(rebasing: a[start..<start + n]), model.window, result: &frame)
                }
                dft.transform(inputReal: frame, inputImaginary: zeros, outputReal: &re, outputImaginary: &im)
                for k in 0..<bins { power[k] = re[k] * re[k] + im[k] * im[k] }
                vDSP_mmul(model.melFilters, 1, power, 1, &mel, 1, vDSP_Length(NemotronDiarizer.mels), 1, vDSP_Length(bins))
                for m in 0..<mel.count { mel[m] = log(mel[m] + NemotronDiarizer.logGuard) }
                pendingMel += mel
                melCount += 1
                if pendingMel.count == NemotronDiarizer.sub * NemotronDiarizer.mels { stackPending() }
            }
            // Drop audio no longer needed by any future frame.
            let keep = melCount * hop
            if keep > 8 * n {
                audio.removeFirst(keep)
                consumedFrames += melCount
                melCount = 0
            }
        }

        private var consumedFrames = 0  // mel frames whose audio was dropped

        /// 8 stacked mel frames [1024] → pre-encoded frame [512] (W [512 × 1024] · x).
        private func stackPending() {
            var out = [Float](repeating: 0, count: NemotronDiarizer.dModel)
            vDSP_mmul(model.preEncode, 1, pendingMel, 1, &out, 1, vDSP_Length(NemotronDiarizer.dModel), 1,
                      vDSP_Length(pendingMel.count))
            embeds += out
            pendingMel.removeAll(keepingCapacity: true)
        }

        private func runSteps(final: Bool) async throws -> [[Float]] {
            let c = config, d = NemotronDiarizer.dModel
            var out: [[Float]] = []
            while true {
                let available = embeds.count / d
                guard nextChunk < available else { break }
                let end = min(nextChunk + c.chunkLength, available)
                if !final, nextChunk + c.chunkLength + c.rightContext > available { break }
                let rc = min(c.rightContext, available - end)
                out += try await step(chunk: nextChunk..<end, rightContext: rc)
                nextChunk = end
            }
            // Embeddings before the next chunk are in the FIFO/cache now: drop them (keep indices relative).
            if nextChunk > 0 {
                embeds.removeFirst(nextChunk * d)
                nextChunk = 0
            }
            if retainActivity { activity += out }
            return out
        }

        private func step(chunk: Range<Int>, rightContext: Int) async throws -> [[Float]] {
            let d = NemotronDiarizer.dModel, s = NemotronDiarizer.speakers, sub = NemotronDiarizer.sub
            let n = config.staticFrames
            let context = cache.cacheCount + cache.fifoCount
            let sequence = cache.cache + cache.fifo + embeds[chunk.lowerBound * d..<(chunk.upperBound + rightContext) * d]
            let valid = sequence.count / d
            precondition(valid <= n, "step sequence \(valid) > static length \(n)")
            var input = sequence
            input += [Float](repeating: 0, count: (n - valid) * d)
            var mask = [Float](repeating: 1, count: valid)
            mask += [Float](repeating: 0, count: n - valid)
            let started = Timestamp.now()
            let result = try await model.runner.run(inputs: ["embeds": (input, [1, n, d]), "mask": (mask, [1, n])],
                                                    output: "probs")
            PerfRecorder.shared.record("diarization.nemotron_step_ms", started.milliseconds(to: .now()))
            steps += 1
            let probs10 = result.values  // [8n × 8]
            // encoder-rate probabilities (mean of 8 sub-frames), zero on padding
            var pooled = [Float](repeating: 0, count: valid * s)
            for t in 0..<valid {
                for u in 0..<sub {
                    let base = ((t * sub) + u) * s
                    for j in 0..<s { pooled[t * s + j] += probs10[base + j] }
                }
            }
            vDSP.divide(pooled, Float(sub), result: &pooled)
            var frames: [[Float]] = []
            frames.reserveCapacity(chunk.count * sub)
            for f in (context * sub)..<((context + chunk.count) * sub) {
                frames.append(Array(probs10[f * s..<(f + 1) * s]))
            }
            cache.update(sequence: sequence, probs: pooled, chunkFrames: chunk.count)
            return frames
        }
    }
}
