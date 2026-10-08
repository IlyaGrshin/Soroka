import CoreAI
import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics
import Synchronization

/// NVIDIA FastConformer transducers exported by `Tools/convert/parakeet`:
/// Parakeet Ultra (TDT, 25 languages incl. ru/en) and Parakeet Unified EN (RNN-T).
/// Encoder: static-shape buckets (`encoder_5s/15s/30s`) on `encoderUnit` (ANE by default), else dynamic `encoder`
/// (or the buckets on the CPU when the asset has no dynamic function).
/// Prediction network + joint run step by step on a separate `cpuOnly` runner (tiny calls, no IOSurface leak).
/// Parakeet Unified ships split per use (`Assets`): each runner loads only its own small asset.
public final class ParakeetEngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    public let modelURL: URL
    public let assets: Assets
    public let encoderUnit: ComputeUnit?
    /// Neural-Engine encoders (offline buckets, streaming window): serve from a CPU specialization if the ANE model is
    /// not ready within this time (first launch after install / OS update: ANE compiler service). nil = wait for the ANE.
    public var cpuBridgeAfter: Duration? = .seconds(2)

    /// Assets per use. Shared layout (`split.py build ane …`, `parakeet_unified_en_v3/`): `<base>_ane_<q>.aimodel` holds
    /// the offline buckets and the streaming window over one weight set (ANE) + `<base>_step_fp16.aimodel`.
    /// Split layout (`Tools/convert/parakeet/split.py`, `parakeet_unified_en_v2/`):
    /// `<base>_offline_<q>.aimodel` (static offline buckets, ANE), `<base>_stream_<q>.aimodel` (static streaming window,
    /// ANE), `<base>_step_fp16.aimodel` (decoder + joint, CPU); `modelURL` may name any of them, missing parts fall back
    /// to `modelURL`. Legacy layout: one asset holds every function (Parakeet Unified 10 functions: its weights were not
    /// shared after compilation — 9.6 GB `.aimodelc`, ~25 s load on every launch).
    public struct Assets: Sendable, Equatable {
        public var offline: URL
        public var stream: URL
        public var step: URL

        /// The asset URLs name the Core AI files (`.aimodel`); a file counts as present when the active runtime's asset is
        /// (`ModelRuntime.asset(for:)`: on Core ML its `.mlmodelc`, the only file a macOS 26 pack installs).
        public static func resolve(_ url: URL) -> Self {
            resolve(url) { FileManager.default.fileExists(atPath: ModelRuntime.asset(for: $0).path) }
        }

        static func resolve(_ url: URL, exists: (URL) -> Bool) -> Self {
            let name = url.deletingPathExtension().lastPathComponent
            guard let role = ["_ane_", "_offline_", "_stream_", "_step_"].lazy.compactMap({ name.range(of: $0) }).first else {
                return Self(offline: url, stream: url, step: url)
            }
            let base = name[..<role.lowerBound], quant = name[role.upperBound...]
            let directory = url.deletingLastPathComponent()
            func existing(_ file: String) -> URL? {
                let candidate = directory.appending(path: file)
                return exists(candidate) ? candidate : nil
            }
            // One shared ANE asset (offline buckets + streaming window, one weight set) wins over the per-use assets.
            let shared = existing("\(base)_ane_\(quant).aimodel")
            return Self(offline: shared ?? existing("\(base)_offline_\(quant).aimodel") ?? url,
                          stream: shared ?? existing("\(base)_stream_\(quant).aimodel") ?? url,
                          step: existing("\(base)_step_fp16.aimodel") ?? url)
        }

        public var all: [URL] { Array(Set([offline, stream, step])).sorted { $0.path < $1.path } }
    }

    let frontend: LogMelFrontend
    private let pieces: [String]
    private let skipIDs: Set<Int>
    private let blankID: Int
    private let durations: [Int]
    private let maxSymbolsPerStep = 10
    let hidden = 640
    private let layers = 2
    /// Runners set by `prepare` / `prepareStreaming`, from `CoreAIRunner.shared`: concurrent preparation shares one
    /// load, and each runner serializes its own `run` calls (overlapping calls into an ANE model hung in Core AI).
    private let loaded = Mutex(Runners())
    private struct Runners: Sendable {
        var encoder: (any ModelRunner)?
        /// Decoder + joint, called step by step through a `TransducerStepSession` (`CoreAITransducerStep` /
        /// `CoreMLTransducerStep`).
        var stepper: (any ModelRunner)?
        var stream: [StreamingLatency: any ModelRunner] = [:]
    }

    public init(modelURL: URL, quantization: String, encoderUnit: ComputeUnit? = .neuralEngine) throws {
        let directory = modelURL.deletingLastPathComponent()
        self.modelURL = modelURL
        assets = Assets.resolve(modelURL)
        self.encoderUnit = encoderUnit
        let config = FrontendConfig(sampleRate: 16_000, nFFT: 512, winLength: 400, hopLength: 160, nMels: 128,
                                    window: "hann_symmetric", center: true, padMode: "constant", power: 2,
                                    logType: "ln", logClampMin: 0, logOffset: 5.960464477539063e-08,
                                    normalize: "per_feature", preemphasis: 0.97, validFramesOnly: true)
        frontend = try LogMelFrontend(config: config,
                                      filters: LogMelFrontend.readFloats(directory.appending(path: "mel_filters.f32")),
                                      window: LogMelFrontend.readFloats(directory.appending(path: "window.f32")))
        let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: "vocab.json"))) as? [String: Any]
        pieces = vocab?["pieces"] as? [String] ?? []
        blankID = vocab?["blank_id"] as? Int ?? pieces.count
        skipIDs = Set(vocab?["special_ids"] as? [Int] ?? [])
        durations = vocab?["durations"] as? [Int] ?? []
        let id = directory.lastPathComponent
        let files = assets.all.map(ModelRuntime.asset(for:))
        descriptor = EngineDescriptor(id: id, languages: id.contains("_en") ? [.en] : [.ru, .en],
                                      backend: files.first?.pathExtension == "mlmodelc" ? .coreML : .coreAI,
                                      quantization: quantization, sizeBytes: files.map(GigaAMEngine.directorySize).reduce(0, +),
                                      streaming: false)
    }

    static let buckets: [(seconds: Int, frames: Int, function: String)] = [
        (5, 500, "encoder_5s"), (15, 1500, "encoder_15s"), (30, 3000, "encoder_30s"),
    ]

    public func prepare() async throws {
        if loaded.withLock({ $0.encoder == nil }) {
            let staticNames = Set(Self.buckets.map(\.function))
            let ane = encoderUnit == .neuralEngine
            let encoder = try await ModelRuntime.shared(url: assets.offline, computeUnit: encoderUnit,
                                                        only: ane ? staticNames : staticNames.union(["encoder"]),
                                                        cpuBridgeAfter: ane ? cpuBridgeAfter : nil)
            loaded.withLock { $0.encoder = $0.encoder ?? encoder }
        }
        try await prepareStepper()
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: nil)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        var stats: DecodeStats?
        return try await transcribe(samples, language: language, stats: &stats)
    }

    /// Text and decode confidence statistics of ≤ 30 s of audio (language ID).
    public func transcribeWithStats(_ samples: [Float]) async throws -> (text: String, stats: DecodeStats) {
        var stats: DecodeStats? = DecodeStats()
        let text = try await transcribe(Array(samples.prefix(30 * 16_000)), language: nil, stats: &stats).text
        return (text, stats ?? DecodeStats())
    }

    func transcribe(_ samples: [Float], language: Language?, stats: inout DecodeStats?) async throws -> Transcription {
        let runners = loaded.withLock { $0 }
        guard let encoder = runners.encoder, let stepper = runners.stepper else {
            throw SorokaError.invalidModel("ParakeetEngine.prepare() not called")
        }
        let duration = AudioFormat.duration(ofSamples: samples.count)
        if samples.count > 30 * 16_000 {
            var parts: [Transcription] = []
            var start = 0
            while start < samples.count {
                let end = min(start + 30 * 16_000, samples.count)
                parts.append(try await transcribe(Array(samples[start..<end]), language: language))
                start = end
            }
            return Transcription(text: parts.map(\.text).filter { !$0.isEmpty }.joined(separator: " "),
                                 language: parts.first?.language, audioDuration: duration)
        }
        try Task.checkCancellation()
        let (features, frames) = frontend.features(samples)
        guard frames >= 9 else { return .empty(duration: duration) }

        let start = Timestamp.now()
        let encoded: [Float]
        let encodedFrames: Int
        let validEncoded = Self.encodedLength(frames)
        // Buckets on the ANE; elsewhere the dynamic `encoder` when the asset has one (split offline asset: buckets only).
        let useBuckets = encoderUnit == .neuralEngine || !encoder.functionNames.contains("encoder")
        if useBuckets, let bucket = Self.buckets.first(where: { frames <= $0.frames }) {
            // Valid frames first, zero-padded to the bucket; the model masks the padding using `length`.
            var padded = [Float](repeating: 0, count: 128 * bucket.frames)
            for m in 0..<128 {
                padded.replaceSubrange(m * bucket.frames..<m * bucket.frames + frames,
                                       with: features[m * frames..<(m + 1) * frames])
            }
            let input = padded
            // An odd count rounded up gives the same masks (every stride-2 stage keeps ceil(n / 2) frames) and stays
            // exact as an fp16 `length` input above 2048 (split offline asset: fp16 length).
            let length = Float(frames + frames % 2)
            let out = try await encoder.run(inputs: ["features": (input, [1, 128, bucket.frames]), "length": ([length], [1])],
                                            output: "encoded", function: bucket.function)
            encoded = out.values
            encodedFrames = out.shape[2]
        } else {
            let out = try await encoder.run(inputs: ["features": (features, [1, 128, frames])], output: "encoded", function: "encoder")
            encoded = out.values
            encodedFrames = out.shape[2]
        }
        let encoderMs = start.milliseconds(to: .now())
        try Task.checkCancellation()

        let decodeStart = Timestamp.now()
        let frameCount = min(validEncoded, encodedFrames)
        stats?.frames = frameCount
        let rows = Self.rows(encoded, stride: encodedFrames, range: 0..<frameCount, hidden: hidden)
        let tokens: [Int]
        if let stepper = stepper as? CoreMLRunner {
            let step = try CoreMLTransducerStep(runner: stepper)
            var state = try await step.initialState(blank: blankID)
            tokens = try await decodeTimed(rows, frames: frameCount, state: &state, step: step, stats: &stats).map(\.token)
        } else if #available(macOS 27, *), let stepper = stepper as? CoreAIRunner {
            let step = coreAIStep(stepper)
            var state = try await step.initialState(blank: blankID)
            tokens = try await decodeTimed(rows, frames: frameCount, state: &state, step: step, stats: &stats).map(\.token)
        } else {
            throw ModelRuntime.unavailable()
        }
        PerfRecorder.shared.record("asr.decode_loop_ms[\(descriptor.variantKey)]", decodeStart.milliseconds(to: .now()))
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.encoder_ms[\(descriptor.variantKey)]", encoderMs)
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        DevProbe.asrCompute(encoderMs: encoderMs, decoderMs: elapsed - encoderMs)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }

        let text = detokenize(tokens).trimmingCharacters(in: .whitespaces)
        return Transcription(text: text, language: language, audioDuration: duration)
    }

    /// T_enc = 3× ((t − 1) / 2 + 1), i.e. ceil(T / 8).
    static func encodedLength(_ frames: Int) -> Int {
        var t = frames
        for _ in 0..<3 { t = (t - 1) / 2 + 1 }
        return t
    }

    @available(macOS 27, *)
    func coreAIStep(_ runner: CoreAIRunner) -> CoreAITransducerStep {
        CoreAITransducerStep(runner: runner, layers: layers, hidden: hidden, durations: !durations.isEmpty)
    }

    /// Encoder output [1, 640, stride] → contiguous float16 rows for frames `range`.
    static func rows(_ encoded: [Float], stride: Int, range: Range<Int>, hidden: Int) -> [Float16] {
        var rows = [Float16](repeating: 0, count: range.count * hidden)
        for d in 0..<hidden {
            for (i, t) in range.enumerated() { rows[i * hidden + d] = Float16(encoded[d * stride + t]) }
        }
        return rows
    }

    /// Greedy TDT (durations present) or RNN-T decoding over `frames` rows, per `model.json` → `decoding`, with the
    /// encoder frame (80 ms, relative to `rows`) each token was emitted at. Hot loop: the step session keeps decoder
    /// outputs in the runtime's own tensors; argmax runs on float16.
    func decodeTimed<S: TransducerStepSession>(_ rows: [Float16], frames: Int, state: inout S.State, step: S,
                                                 stats: inout DecodeStats?) async throws -> [(token: Int, frame: Int)] {
        var tokens: [(token: Int, frame: Int)] = []
        var t = 0
        var symbols = 0
        while t < frames {
            let out = try await step.joint(rows[t * hidden..<(t + 1) * hidden], state, logits: stats != nil)
            let k = out.token
            if let logits = out.logits { stats?.add(logits: logits, blank: blankID, chosen: k) }
            var advance = durations.isEmpty ? 0 : durations[out.duration ?? 0]
            if k != blankID {
                tokens.append((k, t))
                state = try await step.predict(k, state)
                symbols += 1
            }
            if durations.isEmpty {
                advance = (k == blankID || symbols >= maxSymbolsPerStep) ? 1 : 0
            } else {
                if k == blankID && advance == 0 { advance = 1 }
                if symbols >= maxSymbolsPerStep && advance == 0 { advance = 1 }
            }
            if advance > 0 {
                symbols = 0
                t += advance
            }
        }
        return tokens
    }

    func detokenize(_ tokens: [Int]) -> String {
        tokens.filter { $0 < pieces.count && !skipIDs.contains($0) }
            .map { pieces[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
    }

    @available(macOS 27, *)
    static func argmax(_ array: NDArray) -> Int {
        let count = array.shape.reduce(1, *)
        func scan<T: BinaryFloatingPoint>(_ p: UnsafePointer<T>) -> Int {
            var best = 0
            var bestValue = p[0]
            for i in 1..<count where p[i] > bestValue {
                bestValue = p[i]
                best = i
            }
            return best
        }
        switch array.scalarType {
        case .float16: return array.view(as: Float16.self).withUnsafePointer { p, _, _ in scan(p) }
        case .float32: return array.view(as: Float.self).withUnsafePointer { p, _, _ in scan(p) }
        default: preconditionFailure("argmax: unsupported \(array.scalarType)")
        }
    }

    // MARK: - Streaming (Parakeet Unified: NeMo buffered streaming with a static window)

    /// Streaming contexts exported as static functions: (left, chunk, right) in 80 ms encoder frames.
    public enum StreamingLatency: String, Sendable {
        case ms160 = "160ms", ms560 = "560ms", ms1120 = "1120ms"
        var context: (left: Int, chunk: Int, right: Int) {
            switch self {
            case .ms160: (70, 1, 1)
            case .ms560: (70, 2, 5)
            case .ms1120: (70, 7, 7)
            }
        }
        var function: String { "encoder_stream_\(rawValue)" }
    }

    /// Loads the static streaming encoder for `latency` (on `encoderUnit`) in addition to the offline functions.
    public func prepareStreaming(_ latency: StreamingLatency) async throws {
        try await prepareStepper()
        if loaded.withLock({ $0.stream[latency] == nil }) {
            let runner = try await ModelRuntime.shared(url: assets.stream, computeUnit: encoderUnit, only: [latency.function],
                                                       cpuBridgeAfter: encoderUnit == .neuralEngine ? cpuBridgeAfter : nil)
            loaded.withLock { $0.stream[latency] = $0.stream[latency] ?? runner }
        }
    }

    private func prepareStepper() async throws {
        guard loaded.withLock({ $0.stepper == nil }) else { return }
        let stepper = try await ModelRuntime.shared(url: assets.step, computeUnit: .cpu, only: ["decoder", "joint"])
        loaded.withLock { $0.stepper = $0.stepper ?? stepper }
    }

    public func makeStream(_ latency: StreamingLatency) async throws -> Stream {
        let runners = loaded.withLock { $0 }
        guard let encoder = runners.stream[latency], let stepper = runners.stepper else {
            throw SorokaError.invalidModel("prepareStreaming(\(latency.rawValue)) not called")
        }
        let decoder: any StreamDecoding
        if let stepper = stepper as? CoreMLRunner {
            let step = try CoreMLTransducerStep(runner: stepper)
            decoder = StreamDecoder(engine: self, step: step, state: try await step.initialState(blank: blankID))
        } else if #available(macOS 27, *), let stepper = stepper as? CoreAIRunner {
            let step = coreAIStep(stepper)
            decoder = StreamDecoder(engine: self, step: step, state: try await step.initialState(blank: blankID))
        } else {
            throw ModelRuntime.unavailable()
        }
        return Stream(engine: self, latency: latency, encoder: encoder, decoder: decoder)
    }

    /// A stream's decoder state on its runtime's step session, type-erased once per hop (`Stream` holds it as a
    /// protocol so the generic decode loop is specialized per runtime).
    protocol StreamDecoding: AnyObject, Sendable {
        /// Decodes `frames` rows carrying the state, then (if `ahead` is non-empty) a greedy hypothesis over the lookahead
        /// rows from a copy of the state that is thrown away.
        func decode(_ rows: [Float16], frames: Int, ahead: [Float16], aheadFrames: Int) async throws
            -> (tokens: [(token: Int, frame: Int)], guessed: [(token: Int, frame: Int)])
    }

    final class StreamDecoder<S: TransducerStepSession>: StreamDecoding, @unchecked Sendable {
        let engine: ParakeetEngine
        let step: S
        var state: S.State

        init(engine: ParakeetEngine, step: S, state: S.State) {
            self.engine = engine
            self.step = step
            self.state = state
        }

        func decode(_ rows: [Float16], frames: Int, ahead: [Float16], aheadFrames: Int) async throws
            -> (tokens: [(token: Int, frame: Int)], guessed: [(token: Int, frame: Int)]) {
            var noStats: DecodeStats?
            let tokens = try await engine.decodeTimed(rows, frames: frames, state: &state, step: step, stats: &noStats)
            guard aheadFrames > 0 else { return (tokens, []) }
            var scratch = state
            let guessed = try await engine.decodeTimed(ahead, frames: aheadFrames, state: &scratch, step: step, stats: &noStats)
            return (tokens, guessed)
        }
    }

    /// One live stream: feed 16 kHz audio, get newly finalized text per hop. Every hop re-encodes the
    /// [left | chunk | right] window (no encoder cache) and decodes only the chunk frames, carrying decoder state.
    ///
    /// Word API (`push` / `finishWords`, live captions): committed words with stream-relative times (seconds since the
    /// first fed sample; a word spans its tokens' emission frames, 80 ms each) and a volatile tail — the word still
    /// open at the chunk end plus a greedy decode of the lookahead frames (right context) from a copy of the decoder
    /// state, so a word is shown ~one hop after it is spoken instead of after the 560 ms lookahead. A word is
    /// committed once the next word starts (or at `finishWords`), so committed words never change.
    public final class Stream: @unchecked Sendable {
        static let frameSamples = 1280
        let engine: ParakeetEngine
        let latency: StreamingLatency
        let encoder: any ModelRunner
        /// Decoder state on the step session of the active runtime.
        let decoder: any StreamDecoding
        private var buffer: [Float] = []
        private var pending: [Float] = []
        private var started = false
        /// Absolute sample index of buffer[0], and of the first audio not yet decoded.
        private var bufferStart = 0
        private var decodedUntil = 0
        public private(set) var text = ""
        /// Finalized tokens grouped into words; the last one may still continue in the next hop.
        private var words = WordAssembler()
        /// Volatile tail after the last hop (open word + lookahead hypothesis).
        public private(set) var volatile: [StreamWord] = []
        /// Decode the lookahead frames into `volatile` (live captions); off for plain text streaming.
        public var volatileTail = true

        init(engine: ParakeetEngine, latency: StreamingLatency, encoder: any ModelRunner, decoder: any StreamDecoding) {
            self.engine = engine
            self.latency = latency
            self.encoder = encoder
            self.decoder = decoder
        }

        /// Appends audio; runs as many hops as the buffered audio allows. Returns text finalized by these hops.
        /// The first hop takes every chunk that fits the static window at once (replayed audio, e.g. after a language
        /// decision, is caught up in one encoder call instead of one per chunk).
        public func feed(_ samples: [Float]) async throws -> String {
            pending += samples
            let (left, chunk, right) = latency.context
            let F = Self.frameSamples
            var out = ""
            while true {
                var chunks = 1
                if !started {
                    let available = (pending.count / F - right) / chunk
                    chunks = max(1, min(available, (left + chunk) / chunk))
                }
                let need = started ? chunk * F : (chunks * chunk + right) * F
                guard pending.count >= need else { break }
                buffer += pending.prefix(need)
                pending.removeFirst(need)
                started = true
                out += try await hop(final: false, chunks: chunks)
            }
            return out
        }

        /// Flushes the remaining audio (the last hop decodes everything after the left context).
        public func finish() async throws -> String {
            buffer += pending
            pending = []
            guard !buffer.isEmpty else { return "" }
            return try await hop(final: true)
        }

        /// `feed` with words: committed words (stream-relative times) and the current volatile tail.
        public func push(_ samples: [Float]) async throws -> StreamUpdate {
            _ = try await feed(samples)
            return StreamUpdate(committed: words.takeCommitted(), volatile: volatile)
        }

        /// `finish` with words: commits everything left (the open word included).
        public func finishWords() async throws -> StreamUpdate {
            _ = try await finish()
            words.close()
            volatile = []
            return StreamUpdate(committed: words.takeCommitted(), volatile: [])
        }

        private func hop(final: Bool, chunks: Int = 1) async throws -> String {
            let (left, chunk, right) = latency.context
            let F = Self.frameSamples
            let maxSamples = (left + chunk + right) * F
            if buffer.count > maxSamples {
                let drop = buffer.count - maxSamples
                buffer.removeFirst(drop)
                bufferStart += drop
            }
            // Frames before `decodedUntil` are left context; decode from there (a chunk, or everything on the final hop).
            let leftFrames = max(0, (decodedUntil - bufferStart) / F)
            let start = Timestamp.now()
            let (features, frames) = engine.frontend.features(buffer)
            guard frames >= 9 else { return "" }
            let windowFrames = (left + chunk + right) * F / 160
            var padded = [Float](repeating: 0, count: 128 * windowFrames)
            let valid = min(frames, windowFrames)
            for m in 0..<128 {
                padded.replaceSubrange(m * windowFrames..<m * windowFrames + valid, with: features[m * frames..<m * frames + valid])
            }
            let encoded = try await encoder.run(inputs: ["features": (padded, [1, 128, windowFrames]), "length": ([Float(valid)], [1])],
                                                output: "encoded", function: latency.function)
            let encodedFrames = encoded.shape[2]
            let usable = min(ParakeetEngine.encodedLength(valid), encodedFrames)
            let from = min(leftFrames, usable)
            let to = final ? usable : min(from + chunk * chunks, usable)
            guard to > from else { return "" }
            decodedUntil = bufferStart + to * F
            let rows = ParakeetEngine.rows(encoded.values, stride: encodedFrames, range: from..<to, hidden: engine.hidden)
            // Lookahead frames: greedy hypothesis from a copy of the decoder state (not carried over).
            let lookahead = volatileTail && !final && usable > to
            let ahead = lookahead ? ParakeetEngine.rows(encoded.values, stride: encodedFrames, range: to..<usable, hidden: engine.hidden) : []
            let (tokens, guessed) = try await decoder.decode(rows, frames: to - from, ahead: ahead, aheadFrames: lookahead ? usable - to : 0)
            let offset = bufferStart + from * F
            for (token, frame) in tokens { words.add(piece: engine.piece(token), frame: frame, offsetSamples: offset) }
            if lookahead {
                var tail = words.openTail()
                for (token, frame) in guessed { tail.add(piece: engine.piece(token), frame: frame, offsetSamples: bufferStart + to * F) }
                tail.close()
                volatile = tail.takeCommitted()
            } else {
                volatile = words.open.map { [$0] } ?? []
            }
            PerfRecorder.shared.record("live.hop_ms[\(engine.descriptor.variantKey)@\(latency.rawValue)]", start.milliseconds(to: .now()))
            let piece = engine.detokenize(tokens.map(\.token))
            text += piece
            return piece
        }
    }

    /// Piece text of a token for word assembly (nil: special / out of range, skipped like `detokenize`).
    func piece(_ token: Int) -> String? {
        token < pieces.count && !skipIDs.contains(token) ? pieces[token] : nil
    }

    /// Groups streamed pieces into words ("▁" starts one) with stream-relative times: a token emitted at encoder
    /// frame `frame` of a decoded range starting at absolute sample `offsetSamples` lies at
    /// `(offsetSamples + frame · 1280) / 16000` s; a word spans [first token's frame, last token's frame + 80 ms).
    /// The last word stays `open` (it may continue with the next hop's pieces) until the next word starts or `close`.
    struct WordAssembler: Sendable {
        static let frameSeconds = 0.08
        private(set) var committed: [StreamWord] = []
        private(set) var open: StreamWord?

        mutating func add(piece: String?, frame: Int, offsetSamples: Int) {
            guard let piece else { return }
            let time = Double(offsetSamples) / 16_000 + Double(frame) * Self.frameSeconds
            let body = piece.replacingOccurrences(of: "▁", with: "")
            if piece.hasPrefix("▁") || open == nil {
                close()
                open = StreamWord(text: body, start: time, end: time + Self.frameSeconds)
            } else {
                open?.text += body
                open?.end = time + Self.frameSeconds
            }
        }

        /// Commits the open word.
        mutating func close() {
            if let word = open, !word.text.isEmpty { committed.append(word) }
            open = nil
        }

        /// Words committed since the last call.
        mutating func takeCommitted() -> [StreamWord] {
            defer { committed = [] }
            return committed
        }

        /// A scratch assembler that continues the open word (volatile hypothesis).
        func openTail() -> Self {
            var tail = Self()
            tail.open = open
            return tail
        }
    }
}
