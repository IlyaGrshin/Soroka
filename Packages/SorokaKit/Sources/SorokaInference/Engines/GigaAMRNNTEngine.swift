import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics
import Synchronization

/// GigaAM-v3 `e2e_rnnt` (MIT), Core ML assets from `Tools/convert/gigaam/coreml`: encoder buckets `encoder_5s…30s` in
/// `gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc` on the Neural Engine (padding is masked in-graph, so buckets don't change the
/// result; on the CPU the same buckets serve), prediction network + joint from `gigaam_v3_e2e_rnnt_step_fp16.mlmodelc`
/// on the CPU, greedy RNN-T. Front-end files (`mel_filters.f32`, `window.f32`, `vocab.json`) sit next to them.
///
/// Greedy decoding (`DecodeMode`): the original loop calls the model `joint` once per frame (+ once per emitted
/// token) and `decoder` once per token. With `rnnt_step_weights.f16` (`Tools/convert/gigaam/export_rnnt_weights.py`)
/// the joint (and optionally the LSTM) run in Swift (`RNNTStepMath`); near-ties are re-scored by the model `joint` so
/// the tokens stay those of the model path. FLEURS-ru (M4, p50, measured on Core AI): decode 11.0 → 2.7 ms per
/// utterance, from ~27% to ~7% of the segment time.
///
/// Contextual biasing: `setBiasPhrases(_:weight:)` boosts phrase tokens during greedy decoding (`PhraseBoostingTree`).
public final class GigaAMRNNTEngine: ASREngine, @unchecked Sendable {
    public enum DecodeMode: String, Sendable, CaseIterable {
        /// One model call per joint/decoder step (original path).
        case model
        /// Joint in Swift, LSTM step in the model; near-ties re-scored by the model joint. Token-identical to `.model`
        /// (300/300 RU test utterances; every Swift/model argmax disagreement had a top-2 margin < 0.02).
        case hybrid
        /// Joint and LSTM in Swift; near-ties re-scored by the model joint. Slightly faster, but the fp32 LSTM state
        /// drifts from the fp16 asset's (≤ 0.4 per step): 1/300 test transcripts differed (punctuation).
        case swift
    }

    public let descriptor: EngineDescriptor
    let encoderURL: URL
    let stepURL: URL
    let encoderUnit: ComputeUnit
    private let frontend: LogMelFrontend
    let pieces: [String]
    private let blankID = 1024
    private let hidden = 320
    private let maxSymbolsPerStep = 10
    /// Loaded runners, set once by `prepare()`. They come from `ModelRuntime.shared`: concurrent `prepare` calls and
    /// other engines on the same asset (dictation, calls) share one load and one encoder `run` queue.
    private let runners = Mutex<Runners?>(nil)
    private struct Runners: Sendable {
        var encoder: any ModelRunner
        /// Decoder + joint, called step by step through an `RNNTStepSession` (`CoreMLRNNTStep`).
        var stepper: any ModelRunner
        /// Buckets above `aneMaxFrames` run on this CPU specialization of the same asset (diagnostics / workaround).
        /// 2026-10-06: the v1 pal6 asset's 10–30 s ANE programs cached around a forced reboot returned garbage; the
        /// `pal6_v2` asset (new programs, linears as 1×1 convs) is correct on the ANE in every bucket (FLEURS-ru 100: 4.95).
        var cpuEncoder: (any ModelRunner)?
    }
    /// Largest input (frames) sent to the ANE encoder (default: all buckets); `SOROKA_ANE_MAX_FRAMES` overrides
    /// (499 = only the 5 s bucket on the ANE, longer inputs on the CPU). Set before `prepare()`.
    public var aneMaxFrames = ProcessInfo.processInfo.environment["SOROKA_ANE_MAX_FRAMES"].flatMap(Int.init) ?? 2999
    /// Swift prediction network + joint (nil when `rnnt_step_weights.f16` is absent).
    private let math: RNNTStepMath?
    /// Phrase tokenizer (Viterbi with `vocab_scores.json`, else longest match over `vocab.json`).
    public let tokenizer: SentencePieceEncoder

    /// Greedy decoder implementation; `.hybrid` by default when the step weights are present.
    public var decodeMode: DecodeMode
    /// Frames scored per joint sgemm while no token is emitted (Swift modes). 1 (sgemv) measured fastest:
    /// emissions every ~3 frames cut the blocks, and small-M sgemm costs more than M sgemv calls.
    public var jointBlock = 1
    /// Top-2 logit margin below which the Swift joint defers to the model joint (fp16 numerics differ ~1e-2).
    public var tieMargin: Float = 0.25
    /// Non-nil: while the ANE encoder is not compiled yet (first launch, new model or OS update: ~1 min), transcribe on
    /// the CPU and switch to the ANE when it is ready (`CoreMLRunner`'s CPU bridge). nil = always wait for the ANE
    /// (benchmarks).
    public var cpuBridgeAfter: Duration? = .seconds(2)
    /// Swapped by `setBiasPhrases` from any thread; each decode takes one snapshot (tree states are per-tree indices).
    private let biasStorage = Mutex<PhraseBoostingTree?>(nil)

    /// - Parameters:
    ///   - directory: the model directory (both assets and the front-end files).
    ///   - stepDirectory: where `rnnt_step_weights.f16` / `vocab_scores.json` live (default: `directory`).
    public init(directory: URL, encoderUnit: ComputeUnit = .neuralEngine, stepDirectory: URL? = nil) throws {
        encoderURL = directory.appending(path: Self.encoderFile)
        stepURL = directory.appending(path: "gigaam_v3_e2e_rnnt_step_fp16.mlmodelc")
        self.encoderUnit = encoderUnit
        frontend = try Self.frontend(directory: directory)
        let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: "vocab.json"))) as? [String: Any]
        let pieces = vocab?["pieces"] as? [String] ?? []
        self.pieces = pieces
        let extras = stepDirectory ?? directory
        let weights = extras.appending(path: "rnnt_step_weights.f16")
        math = FileManager.default.fileExists(atPath: weights.path) ? try RNNTStepMath(url: weights) : nil
        let scores = extras.appending(path: "vocab_scores.json")
        let scored = FileManager.default.fileExists(atPath: scores.path) ? try SentencePieceEncoder(scoresURL: scores) : nil
        tokenizer = scored.flatMap { $0.pieces == pieces ? $0 : nil } ?? SentencePieceEncoder(pieces: pieces)
        decodeMode = math == nil ? .model : .hybrid
        descriptor = EngineDescriptor(id: "gigaam_v3_e2e_rnnt", languages: [.ru], backend: .coreML,
                                      quantization: encoderUnit == .neuralEngine ? "fp16_ane" : "fp16",
                                      sizeBytes: Self.directorySize(encoderURL) + Self.directorySize(stepURL),
                                      streaming: false)
    }

    /// The encoder asset's file name (routing and the pack layout name it too).
    static let encoderFile = "gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc"

    /// GigaAM-v3 front-end (from `Tools/convert/gigaam/out/frontend.json`): 64 HTK mels, n_fft 320, hop 160,
    /// no centering, bf16-rounded periodic Hann (`window.f32`), ln(clamp(x, 1e-9, 1e9)), no normalization.
    static func frontend(directory: URL) throws -> LogMelFrontend {
        let config = FrontendConfig(sampleRate: 16_000, nFFT: 320, winLength: 320, hopLength: 160, nMels: 64,
                                    window: "hann", center: false, padMode: "constant", power: 2, logType: "ln",
                                    logClampMin: 1e-9, logOffset: 0, normalize: "none")
        let window = directory.appending(path: "window.f32")
        return try LogMelFrontend(
            config: config,
            filters: LogMelFrontend.readFloats(directory.appending(path: "mel_filters.f32")),
            window: FileManager.default.fileExists(atPath: window.path) ? LogMelFrontend.readFloats(window) : nil)
    }

    public static func directorySize(_ url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) else {
            return (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init) ?? 0
        }
        var total: Int64 = 0
        for case let file as URL in enumerator {
            total += Int64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }

    /// Trailing characters of a bias phrase left to the model (Russian case endings), see `PhraseBoostingTree`.
    public var inflectionSlack = 2
    /// Inside a partially matched phrase, let a boosted continuation win over blank (else biasing only picks among
    /// non-blank tokens when the model emits one, like NeMo's greedy fusion).
    public var biasOverBlank = true

    /// Phrases to boost (names, terms); `weight` is the bonus per matched token in log-probability units.
    /// Each phrase is boosted as given and with a capitalized first letter. Returns the phrases that could
    /// not be tokenized. An empty list turns biasing off.
    @discardableResult
    public func setBiasPhrases(_ phrases: [String], weight: Float = 3) -> [String] {
        setBiasPhrases([(phrases, weight)])
    }

    /// Phrase groups with their own weights: the user's terms (`defaultBiasWeight`) and the built-in design/development
    /// list (`builtinBiasWeight`: a long list of common-sounding jargon needs a lighter touch). A phrase in several
    /// groups gets the highest weight. Returns the phrases that could not be tokenized.
    @discardableResult
    public func setBiasPhrases(_ groups: [(phrases: [String], weight: Float)]) -> [String] {
        var sequences: [(tokens: [Int], weight: Float)] = []
        var failed: [String] = []
        for (phrases, weight) in groups {
            failed += addBiasSequences(phrases, weight: weight, to: &sequences)
        }
        let lengths = tokenizer.pieces.map { $0.replacingOccurrences(of: "▁", with: "").count }
        let tree = PhraseBoostingTree(phrases: sequences, tokenLength: { lengths[$0] }, inflectionSlack: inflectionSlack)
        biasStorage.withLock { $0 = tree.isEmpty ? nil : tree }
        return failed
    }

    /// Bonus per matched token for the user's terms (measured on rare names, `RESULTS_rnnt.md`).
    public static let defaultBiasWeight: Float = 3
    /// Bonus for the built-in design/development list (plan.md «Встроенный словарь для дизайна и разработки»).
    public static let builtinBiasWeight: Float = 1.25

    private func addBiasSequences(_ phrases: [String], weight: Float, to sequences: inout [(tokens: [Int], weight: Float)]) -> [String] {
        var failed: [String] = []
        for phrase in phrases {
            let trimmed = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            // As given and capitalized (sentence start). Lowercase variants were tried: their first pieces are
            // common words ("▁пост", "▁ко"), which cost +0.3 pp WER on FLEURS with an unrelated list.
            var variants = [trimmed]
            let capitalized = trimmed.prefix(1).uppercased() + trimmed.dropFirst()
            if capitalized != trimmed { variants.append(capitalized) }
            let encoded = variants.compactMap { tokenizer.encode($0) }
            if encoded.isEmpty { failed.append(trimmed) }
            sequences += encoded.map { ($0, weight) }
        }
        return failed
    }

    public var biasPhraseCount: Int { biasStorage.withLock { $0?.phraseCount ?? 0 } }

    public func prepare() async throws {
        if runners.withLock({ $0 == nil }) {
            let encoder = try await ModelRuntime.shared(url: encoderURL, computeUnit: encoderUnit,
                                                        only: Set(Self.buckets.map(\.function)), cpuBridgeAfter: cpuBridgeAfter)
            let stepper = try await ModelRuntime.shared(url: stepURL, computeUnit: .cpu, only: ["decoder", "joint"])
            var cpuEncoder: (any ModelRunner)?
            if encoderUnit == .neuralEngine, aneMaxFrames < Self.buckets.last!.frames {
                let long = Set(Self.buckets.filter { $0.frames > aneMaxFrames }.map(\.function))
                cpuEncoder = try await ModelRuntime.shared(url: encoderURL, computeUnit: .cpu, only: long)
            }
            let loaded = Runners(encoder: encoder, stepper: stepper, cpuEncoder: cpuEncoder)
            runners.withLock { $0 = $0 ?? loaded }
        }
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: .ru)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    static let buckets: [(seconds: Int, frames: Int, function: String)] = [
        (5, 499, "encoder_5s"), (10, 999, "encoder_10s"), (15, 1499, "encoder_15s"),
        (20, 1999, "encoder_20s"), (30, 2999, "encoder_30s"),
    ]

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        let duration = AudioFormat.duration(ofSamples: samples.count)
        guard samples.count <= 30 * 16_000 else {
            // Longer than 30 s: split (dictation/call segments are cut at pauses well before this).
            let half = samples.count / 2
            let a = try await transcribe(Array(samples[..<half]), language: language)
            let b = try await transcribe(Array(samples[half...]), language: language)
            return Transcription(text: [a.text, b.text].filter { !$0.isEmpty }.joined(separator: " "), language: .ru,
                                 audioDuration: duration)
        }
        let start = Timestamp.now()
        guard let result = try await recognize(samples) else { return .empty(duration: duration) }
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.encoder_ms[\(descriptor.variantKey)]", result.encoderMs)
        PerfRecorder.shared.record("asr.decode_ms[\(descriptor.variantKey)]", result.decodeMs)
        DevProbe.asrCompute(encoderMs: result.encoderMs, decoderMs: result.decodeMs)
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }
        let text = result.tokens.filter { $0 > 0 && $0 < pieces.count }.map { pieces[$0] }.joined()
            .replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces)
        let words = words(result.tokens, frames: result.frames, offset: 0, confidences: result.confidences)
            .map { Word(text: $0.text, start: $0.start, end: $0.end, confidence: $0.confidence) }
        return Transcription(text: text, language: .ru, words: words, audioDuration: duration)
    }

    /// Text and decode confidence statistics of ≤ 30 s of audio (language ID); nil if too short to decode.
    public func transcribeWithStats(_ samples: [Float]) async throws -> (text: String, stats: DecodeStats)? {
        guard let result = try await recognize(Array(samples.prefix(30 * 16_000)), collectStats: true),
              let stats = result.stats else { return nil }
        let text = result.tokens.filter { $0 > 0 && $0 < pieces.count }.map { pieces[$0] }.joined()
            .replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces)
        return (text, stats)
    }

    /// Encoder output of ≤ 30 s of audio as the decoder sees it: [1, 320, bucket T'] and the valid frame count; nil if
    /// too short. Diagnostics (runtime parity in the bench).
    public func encoderOutput(_ samples: [Float]) async throws -> (values: [Float], shape: [Int], valid: Int, function: String)? {
        guard let loaded = runners.withLock({ $0 }) else { throw SorokaError.invalidModel("GigaAMRNNTEngine.prepare() not called") }
        let (features, frames) = frontend.features(Array(samples.prefix(30 * 16_000)))
        guard frames >= 16, let bucket = Self.buckets.first(where: { frames <= $0.frames }) else { return nil }
        var padded = [Float](repeating: 0, count: 64 * bucket.frames)
        for m in 0..<64 {
            padded.replaceSubrange(m * bucket.frames..<m * bucket.frames + frames, with: features[m * frames..<(m + 1) * frames])
        }
        let runner = bucket.frames > aneMaxFrames ? (loaded.cpuEncoder ?? loaded.encoder) : loaded.encoder
        let encoded = try await runner.run(inputs: ["features": (padded, [1, 64, bucket.frames]), "length": ([Float(frames)], [1])],
                                           output: "encoded", function: bucket.function)
        return (encoded.values, encoded.shape, min(Self.encodedLength(frames), encoded.shape[2]), bucket.function)
    }

    /// Greedy tokens of ≤ 30 s of audio, the encoder frame (40 ms) each was emitted at and its posterior (softmax of
    /// the joint logits at the emission, before biasing); nil if too short.
    /// `collectStats`: also return the decode's confidence statistics (language ID).
    func recognize(_ samples: [Float], collectStats: Bool = false)
        async throws -> (tokens: [Int], frames: [Int], confidences: [Float], encoderMs: Double, decodeMs: Double,
                         stats: DecodeStats?)? {
        guard let loaded = runners.withLock({ $0 }) else { throw SorokaError.invalidModel("GigaAMRNNTEngine.prepare() not called") }
        let encoder = loaded.encoder
        // An obsolete pass (superseded speculation, live partial) stops before it takes the encoder (the runner's gate
        // also drops it while queued) and before decoding.
        try Task.checkCancellation()
        let (features, frames) = frontend.features(samples)
        guard frames >= 16, let bucket = Self.buckets.first(where: { frames <= $0.frames }) else { return nil }
        let start = Timestamp.now()
        var padded = [Float](repeating: 0, count: 64 * bucket.frames)
        for m in 0..<64 {
            padded.replaceSubrange(m * bucket.frames..<m * bucket.frames + frames, with: features[m * frames..<(m + 1) * frames])
        }
        let input = padded
        let runner = bucket.frames > aneMaxFrames ? (loaded.cpuEncoder ?? encoder) : encoder
        let encoded = try await runner.run(inputs: ["features": (input, [1, 64, bucket.frames]), "length": ([Float(frames)], [1])],
                                           output: "encoded", function: bucket.function)
        let stride = encoded.shape[2]
        let valid = min(Self.encodedLength(frames), stride)
        let encoderMs = start.milliseconds(to: .now())
        try Task.checkCancellation()

        let decodeStart = Timestamp.now()
        var stats: DecodeStats? = collectStats ? DecodeStats() : nil
        stats?.frames = valid
        // Encoder frames as contiguous rows [T, 320] (encoded is [1, 320, T]); values are fp16-exact.
        var rows = [Float](repeating: 0, count: valid * hidden)
        encoded.values.withUnsafeBufferPointer { src in
            rows.withUnsafeMutableBufferPointer { dst in
                for d in 0..<hidden { for t in 0..<valid { dst[t * hidden + d] = src[d * stride + t] } }
            }
        }
        let decoded: (tokens: [Int], frames: [Int], confidences: [Float])
        guard let stepper = loaded.stepper as? CoreMLRunner else {
            throw SorokaError.invalidModel("\(stepURL.lastPathComponent): no Core ML decoder/joint runner")
        }
        var step = try stepper.rnntStep(hidden: hidden, vocab: blankID + 1)
        decoded = try await decode(rows, frames: valid, step: &step, stats: &stats)
        return (decoded.tokens, decoded.frames, decoded.confidences, encoderMs, decodeStart.milliseconds(to: .now()), stats)
    }

    private func decode<S: RNNTStepSession>(_ rows: [Float], frames valid: Int, step: inout S, stats: inout DecodeStats?)
        async throws -> (tokens: [Int], frames: [Int], confidences: [Float]) {
        if let math, decodeMode != .model {
            return try await decodeSwift(rows, frames: valid, math: math, step: &step, stats: &stats)
        }
        return try await decodeModelJoint(rows, frames: valid, step: &step, stats: &stats)
    }

    /// Original greedy loop: one model `joint` per step and one `decoder` per emitted token.
    private func decodeModelJoint<S: RNNTStepSession>(_ rows: [Float], frames valid: Int, step: inout S,
                                                      stats: inout DecodeStats?) async throws -> (tokens: [Int], frames: [Int], confidences: [Float]) {
        let bias = biasStorage.withLock { $0 }
        var decoderOut = try await step.predict(blankID)
        var tokens: [Int] = []
        var emittedAt: [Int] = []
        var confidences: [Float] = []
        var state = 0
        for t in 0..<valid {
            for _ in 0..<maxSymbolsPerStep {
                let logits = try await step.joint(frame: rows[t * hidden..<(t + 1) * hidden], decoderOut: decoderOut)
                var k = Self.argmax(logits)
                if stats != nil { stats?.add(logits: logits, blank: blankID, chosen: k) }
                if let bias, k != blankID || (biasOverBlank && state != 0) {
                    k = logits.withUnsafeBufferPointer { bias.choose($0.baseAddress!, blank: blankID, rawBest: k, state: state,
                                                                     overBlank: biasOverBlank) }
                }
                if k == blankID { break }
                if let bias { state = bias.next(state, k) }
                tokens.append(k)
                emittedAt.append(t)
                let chosen = k
                confidences.append(logits.withUnsafeBufferPointer {
                    RNNTStepMath.posterior($0.baseAddress!, count: $0.count, of: chosen)
                })
                decoderOut = try await step.predict(k) // state changes only after a non-blank emission
            }
        }
        return (tokens, emittedAt, confidences)
    }

    /// First index of the largest value (as `ParakeetEngine.argmax`).
    static func argmax(_ values: [Float]) -> Int {
        var best = 0
        for i in values.indices.dropFirst() where values[i] > values[best] { best = i }
        return best
    }

    /// Greedy loop with the joint in Swift: while nothing is emitted the decoder output is constant, so `jointBlock`
    /// frames can be scored with one sgemm; the block is cut at the first emission. Same decisions as
    /// `decodeModelJoint` (near-ties are re-scored by the model joint).
    private func decodeSwift<S: RNNTStepSession>(_ rows: [Float], frames valid: Int, math: RNNTStepMath, step: inout S,
                                                 stats: inout DecodeStats?) async throws -> (tokens: [Int], frames: [Int], confidences: [Float]) {
        let bias = biasStorage.withLock { $0 }
        let vocab = math.vocab, n = hidden
        let block = max(1, jointBlock)
        let modelLSTM = decodeMode == .hybrid
        var lstm = math.zeroState()
        var decoderOut = [Float](repeating: 0, count: n)
        if modelLSTM {
            decoderOut = try await step.predict(blankID)
        } else {
            lstm = math.predict(blankID, lstm)
            decoderOut = lstm.decoderOut
        }

        var logits = [Float](repeating: 0, count: block * vocab)
        var input = [Float](repeating: 0, count: block * n)
        var tokens: [Int] = []
        var emittedAt: [Int] = []
        var confidences: [Float] = []
        var biasState = 0
        var deferred = 0
        var t = 0
        var symbols = 0  // tokens emitted at frame t
        while t < valid {
            let count = min(block, valid - t)
            rows.withUnsafeBufferPointer { r in
                decoderOut.withUnsafeBufferPointer { d in
                    input.withUnsafeMutableBufferPointer { x in
                        logits.withUnsafeMutableBufferPointer { l in
                            math.joint(encoder: r.baseAddress! + t * n, rows: count, decoderOut: d.baseAddress!,
                                       input: x.baseAddress!, logits: l.baseAddress!)
                        }
                    }
                }
            }
            var emitted = false
            for r in 0..<count {
                let frame = t + r
                var (k, margin) = logits.withUnsafeMutableBufferPointer { RNNTStepMath.top2($0.baseAddress! + r * vocab, count: vocab) }
                if margin < tieMargin {
                    deferred += 1
                    let exact = try await step.joint(frame: rows[frame * n..<(frame + 1) * n], decoderOut: decoderOut)
                    logits.replaceSubrange(r * vocab..<(r + 1) * vocab, with: exact)
                    k = logits.withUnsafeMutableBufferPointer { RNNTStepMath.top2($0.baseAddress! + r * vocab, count: vocab).best }
                }
                if stats != nil {
                    let chosen = k
                    logits.withUnsafeBufferPointer {
                        stats?.add(logits: $0.baseAddress! + r * vocab, count: vocab, blank: blankID, chosen: chosen)
                    }
                }
                if let bias, k != blankID || (biasOverBlank && biasState != 0) {
                    k = logits.withUnsafeBufferPointer { bias.choose($0.baseAddress! + r * vocab, blank: blankID, rawBest: k,
                                                                     state: biasState, overBlank: biasOverBlank) }
                }
                if k == blankID { continue }
                if let bias { biasState = bias.next(biasState, k) }
                tokens.append(k)
                emittedAt.append(frame)
                let chosen = k
                confidences.append(logits.withUnsafeBufferPointer {
                    RNNTStepMath.posterior($0.baseAddress! + r * vocab, count: vocab, of: chosen)
                })
                if modelLSTM {
                    decoderOut = try await step.predict(k)
                } else {
                    lstm = math.predict(k, lstm)
                    decoderOut = lstm.decoderOut
                }
                symbols = r == 0 ? symbols + 1 : 1
                if symbols >= maxSymbolsPerStep {
                    t = frame + 1
                    symbols = 0
                } else {
                    t = frame
                }
                emitted = true
                break
            }
            if !emitted {
                t += count
                symbols = 0
            }
        }
        PerfRecorder.shared.record("asr.rnnt_deferred[\(descriptor.variantKey)]", Double(deferred))
        return (tokens, emittedAt, confidences)
    }

    /// Two stride-2 subsampling stages: T′ = ((T − 1) / 2 + 1 − 1) / 2 + 1.
    static func encodedLength(_ frames: Int) -> Int { ((frames - 1) / 2 + 1 - 1) / 2 + 1 }
}
