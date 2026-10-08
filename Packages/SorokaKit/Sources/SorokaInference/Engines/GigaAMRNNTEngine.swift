import CoreAI
import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics
import Synchronization

/// GigaAM-v3 `e2e_rnnt` (MIT) from `Tools/convert/gigaam/out/e2e_rnnt` (see its `model.json`):
/// encoder buckets `encoder_5s…30s` in `…_fp16_ane.aimodel` on the Neural Engine (padding is masked in-graph, so
/// buckets don't change the result), prediction network + joint from `…_fp16.aimodel` on CPU, greedy RNN-T.
///
/// Greedy decoding (`DecodeMode`): the original loop calls the Core AI `joint` once per frame (+ once per emitted
/// token) and `decoder` once per token, ~30 µs of runtime overhead each. With `rnnt_step_weights.f16`
/// (`Tools/convert/gigaam/export_rnnt_weights.py`) the joint — and optionally the LSTM — run in Swift
/// (`RNNTStepMath`); near-ties are re-scored by the Core AI `joint` so the tokens stay those of the Core AI path.
/// FLEURS-ru (M4, p50): decode 11.0 → 2.7 ms per utterance, from ~27% to ~7% of the segment time.
///
/// Contextual biasing: `setBiasPhrases(_:weight:)` boosts phrase tokens during greedy decoding (`PhraseBoostingTree`).
public final class GigaAMRNNTEngine: ASREngine, @unchecked Sendable {
    public enum DecodeMode: String, Sendable, CaseIterable {
        /// One Core AI call per joint/decoder step (original path).
        case coreAI = "coreai"
        /// Joint in Swift, LSTM step in Core AI; near-ties re-scored by the Core AI joint. Token-identical to
        /// `.coreAI` (300/300 RU test utterances; every Swift/Core AI argmax disagreement had a top-2 margin < 0.02).
        case hybrid
        /// Joint and LSTM in Swift; near-ties re-scored by the Core AI joint. Slightly faster, but the fp32 LSTM state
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
    /// Loaded runners, set once by `prepare()`. They come from `CoreAIRunner.shared`: concurrent `prepare` calls and
    /// other engines on the same asset (dictation, calls) share one load and one encoder `run` queue.
    private let runners = Mutex<Runners?>(nil)
    private struct Runners: Sendable {
        var encoder: any ModelRunner
        /// Decoder + joint, called step by step with `NDArray`s (Core AI only for now, see `ModelRunner`).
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
    /// Top-2 logit margin below which the Swift joint defers to the Core AI joint (fp16 numerics differ ~1e-2).
    public var tieMargin: Float = 0.25
    /// ANE encoder not ready after this long (first launch: the ANE compiler needs ~1 min even with the AOT
    /// `.aimodelc`) → transcribe on a CPU specialization meanwhile (4.2 s cold, 27 ms per 5 s) and switch to the ANE
    /// when it is ready. nil = always wait for the ANE (benchmarks).
    public var cpuBridgeAfter: Duration? = .seconds(2)
    /// Swapped by `setBiasPhrases` from any thread; each decode takes one snapshot (tree states are per-tree indices).
    private let biasStorage = Mutex<PhraseBoostingTree?>(nil)

    /// - Parameters:
    ///   - directory: `…/gigaam/out/e2e_rnnt` (contains both assets and the front-end files).
    ///   - stepDirectory: where `rnnt_step_weights.f16` / `vocab_scores.json` live (default: `directory`).
    public init(directory: URL, encoderUnit: ComputeUnit = .neuralEngine, stepDirectory: URL? = nil) throws {
        encoderURL = directory.appending(path: encoderUnit == .neuralEngine ? "gigaam_v3_e2e_rnnt_fp16_ane.aimodel"
                                                                              : "gigaam_v3_e2e_rnnt_fp16.aimodel")
        // 3 MB decoder+joint asset when present (bit-identical to the full fp16 asset's functions).
        let step = directory.appending(path: "gigaam_v3_e2e_rnnt_step_fp16.aimodel")
        stepURL = FileManager.default.fileExists(atPath: step.path) ? step : directory.appending(path: "gigaam_v3_e2e_rnnt_fp16.aimodel")
        self.encoderUnit = encoderUnit
        frontend = try GigaAMEngine.frontend(directory: directory)
        let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: "vocab.json"))) as? [String: Any]
        let pieces = vocab?["pieces"] as? [String] ?? []
        self.pieces = pieces
        let extras = stepDirectory ?? directory
        let weights = extras.appending(path: "rnnt_step_weights.f16")
        math = FileManager.default.fileExists(atPath: weights.path) ? try RNNTStepMath(url: weights) : nil
        let scores = extras.appending(path: "vocab_scores.json")
        let scored = FileManager.default.fileExists(atPath: scores.path) ? try SentencePieceEncoder(scoresURL: scores) : nil
        tokenizer = scored.flatMap { $0.pieces == pieces ? $0 : nil } ?? SentencePieceEncoder(pieces: pieces)
        decodeMode = math == nil ? .coreAI : .hybrid
        descriptor = EngineDescriptor(id: "gigaam_v3_e2e_rnnt", languages: [.ru], backend: .coreAI,
                                      quantization: encoderUnit == .neuralEngine ? "fp16_ane" : "fp16",
                                      sizeBytes: GigaAMEngine.directorySize(encoderURL)
                                          + (encoderURL == stepURL ? 0 : GigaAMEngine.directorySize(stepURL)),
                                      streaming: false)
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
        var sequences: [[Int]] = []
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
            sequences += encoded
        }
        let lengths = tokenizer.pieces.map { $0.replacingOccurrences(of: "▁", with: "").count }
        let tree = PhraseBoostingTree(phrases: sequences, weight: weight, tokenLength: { lengths[$0] },
                                      inflectionSlack: inflectionSlack)
        biasStorage.withLock { $0 = tree.isEmpty ? nil : tree }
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

    /// Greedy tokens of ≤ 30 s of audio, the encoder frame (40 ms) each was emitted at and its posterior (softmax of
    /// the joint logits at the emission, before biasing); nil if too short.
    /// `collectStats`: also return the decode's confidence statistics (language ID).
    func recognize(_ samples: [Float], collectStats: Bool = false)
        async throws -> (tokens: [Int], frames: [Int], confidences: [Float], encoderMs: Double, decodeMs: Double,
                         stats: DecodeStats?)? {
        guard let loaded = runners.withLock({ $0 }) else { throw SorokaError.invalidModel("GigaAMRNNTEngine.prepare() not called") }
        guard #available(macOS 27, *), let stepper = loaded.stepper as? CoreAIRunner else { throw ModelRuntime.unavailable() }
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
        let decoded: (tokens: [Int], frames: [Int], confidences: [Float])
        var stats: DecodeStats? = collectStats ? DecodeStats() : nil
        stats?.frames = valid
        if let math, decodeMode != .coreAI {
            // Encoder frames as contiguous rows [T, 320] (encoded is [1, 320, T]); values are fp16-exact.
            var rows = [Float](repeating: 0, count: valid * hidden)
            encoded.values.withUnsafeBufferPointer { src in
                rows.withUnsafeMutableBufferPointer { dst in
                    for d in 0..<hidden { for t in 0..<valid { dst[t * hidden + d] = src[d * stride + t] } }
                }
            }
            decoded = try await decodeSwift(rows, frames: valid, math: math, stepper: stepper, stats: &stats)
        } else {
            var rows = [Float16](repeating: 0, count: valid * hidden)
            for d in 0..<hidden { for t in 0..<valid { rows[t * hidden + d] = Float16(encoded.values[d * stride + t]) } }
            decoded = try await decodeCoreAI(rows, frames: valid, stepper: stepper, stats: &stats)
        }
        return (decoded.tokens, decoded.frames, decoded.confidences, encoderMs, decodeStart.milliseconds(to: .now()), stats)
    }

    /// Original greedy loop: one Core AI `joint` per step and one `decoder` per emitted token.
    @available(macOS 27, *)
    private func decodeCoreAI(_ rows: [Float16], frames valid: Int, stepper: CoreAIRunner,
                              stats: inout DecodeStats?) async throws -> (tokens: [Int], frames: [Int], confidences: [Float]) {
        let bias = biasStorage.withLock { $0 }
        let zeros = NDArray.copying([Float16](repeating: 0, count: hidden), shape: [1, 1, hidden], scalarType: .float16)
        var h = zeros, c = zeros
        func predict(_ token: Int) async throws -> NDArray {
            let out = try await stepper.call("decoder", ["token": NDArray(scalars: [Int32(token)], shape: [1, 1]), "h": h, "c": c],
                                             outputs: ["decoder_out", "h_out", "c_out"])
            h = out[1]; c = out[2]
            return out[0]
        }
        var decoderOut = try await predict(blankID)
        var tokens: [Int] = []
        var emittedAt: [Int] = []
        var confidences: [Float] = []
        var state = 0
        var scores = [Float](repeating: 0, count: blankID + 1)
        for t in 0..<valid {
            let frame = NDArray.copying(Array(rows[t * hidden..<(t + 1) * hidden]), shape: [1, hidden], scalarType: .float16)
            for _ in 0..<maxSymbolsPerStep {
                let logits = try await stepper.call("joint", ["encoder_frame": frame, "decoder_out": decoderOut],
                                                    outputs: ["token_logits"])[0]
                var k = ParakeetEngine.argmax(logits)
                let raw = k == blankID ? [] : CoreAIRunner.floats(from: logits)
                if stats != nil { stats?.add(logits: CoreAIRunner.floats(from: logits), blank: blankID, chosen: k) }
                if let bias, k != blankID || (biasOverBlank && state != 0) {
                    scores = CoreAIRunner.floats(from: logits)
                    k = scores.withUnsafeBufferPointer { bias.choose($0.baseAddress!, blank: blankID, rawBest: k, state: state,
                                                                     overBlank: biasOverBlank) }
                }
                if k == blankID { break }
                if let bias { state = bias.next(state, k) }
                tokens.append(k)
                emittedAt.append(t)
                let chosen = k
                confidences.append(raw.isEmpty ? 0 : raw.withUnsafeBufferPointer {
                    RNNTStepMath.posterior($0.baseAddress!, count: $0.count, of: chosen)
                })
                decoderOut = try await predict(k) // state changes only after a non-blank emission
            }
        }
        return (tokens, emittedAt, confidences)
    }

    /// Greedy loop with the joint in Swift: while nothing is emitted the decoder output is constant, so `jointBlock`
    /// frames can be scored with one sgemm; the block is cut at the first emission. Same decisions as `decodeCoreAI`
    /// (near-ties are re-scored by the Core AI joint).
    @available(macOS 27, *)
    private func decodeSwift(_ rows: [Float], frames valid: Int, math: RNNTStepMath, stepper: CoreAIRunner,
                             stats: inout DecodeStats?) async throws -> (tokens: [Int], frames: [Int], confidences: [Float]) {
        let bias = biasStorage.withLock { $0 }
        let vocab = math.vocab, n = hidden
        let block = max(1, jointBlock)
        let coreLSTM = decodeMode == .hybrid
        // Core AI decoder state (hybrid) and its fp16 output mirrored as Float for the Swift joint.
        let zeros = NDArray.copying([Float16](repeating: 0, count: n), shape: [1, 1, n], scalarType: .float16)
        var h = zeros, c = zeros
        var coreDecoderOut: NDArray?
        var lstm = math.zeroState()
        var decoderOut = [Float](repeating: 0, count: n)
        var tokenInput = NDArray(scalars: [Int32(blankID)], shape: [1, 1])
        func predict(_ token: Int) async throws {
            if coreLSTM {
                tokenInput.overwrite(with: [Int32(token)])
                let out = try await stepper.call("decoder", ["token": tokenInput, "h": h, "c": c],
                                                 outputs: ["decoder_out", "h_out", "c_out"])
                h = out[1]; c = out[2]
                coreDecoderOut = out[0]
                decoderOut = CoreAIRunner.floats(from: out[0])
            } else {
                lstm = math.predict(token, lstm)
                decoderOut = lstm.decoderOut
            }
        }
        try await predict(blankID)
        var frameInput = NDArray(shape: [1, n], scalarType: .float16)
        /// Exact logits of the Core AI joint for frame `t` (near-ties only).
        func exactLogits(_ t: Int) async throws -> [Float] {
            frameInput.overwrite(with: rows[t * n..<(t + 1) * n].map(Float16.init))
            let dec = coreDecoderOut ?? NDArray.copying(decoderOut.map(Float16.init), shape: [1, n], scalarType: .float16)
            let out = try await stepper.call("joint", ["encoder_frame": frameInput, "decoder_out": dec], outputs: ["token_logits"])[0]
            return CoreAIRunner.floats(from: out)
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
                    logits.replaceSubrange(r * vocab..<(r + 1) * vocab, with: try await exactLogits(frame))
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
                try await predict(k)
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
