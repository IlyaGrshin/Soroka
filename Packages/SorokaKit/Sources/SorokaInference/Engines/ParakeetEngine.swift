import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics
import Synchronization

/// NVIDIA FastConformer transducers exported by `Tools/convert/parakeet`:
/// Parakeet Ultra (TDT, 25 languages incl. ru/en; bench only) and Parakeet Unified EN (RNN-T).
/// Encoder: static-shape buckets (`encoder_5s/15s/30s`) on `encoderUnit` (ANE by default).
/// Prediction network + joint run step by step on a separate `cpuOnly` runner (tiny calls).
public final class ParakeetEngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    public let modelURL: URL
    public let assets: Assets
    public let encoderUnit: ComputeUnit?
    /// Neural-Engine encoder: serve from a CPU specialization while the ANE model
    /// compiles (first launch after install / OS update: ANE compiler service). false = wait for the ANE.
    public var cpuBridge = true

    /// The assets (`Tools/convert/parakeet/coreml`): `<base>_ane_<q>.mlmodelc` holds the offline buckets and
    /// streaming windows Soroka does not load, over one weight set (ANE), `<base>_step_fp16.mlmodelc` the decoder + joint (CPU). `modelURL`
    /// may name either; a missing sibling falls back to `modelURL`, and an asset without a role in its name holds every
    /// function.
    public struct Assets: Sendable, Equatable {
        public var encoder: URL
        public var step: URL

        public static func resolve(_ url: URL) -> Self {
            resolve(url) { FileManager.default.fileExists(atPath: $0.path) }
        }

        static func resolve(_ url: URL, exists: (URL) -> Bool) -> Self {
            let name = url.deletingPathExtension().lastPathComponent
            guard let role = ["_ane_", "_step_"].lazy.compactMap({ name.range(of: $0) }).first else {
                return Self(encoder: url, step: url)
            }
            let base = name[..<role.lowerBound], quant = name[role.upperBound...]
            let directory = url.deletingLastPathComponent()
            func existing(_ file: String) -> URL? {
                let candidate = directory.appending(path: file)
                return exists(candidate) ? candidate : nil
            }
            let ext = url.pathExtension
            return Self(encoder: existing("\(base)_ane_\(quant).\(ext)") ?? url,
                        step: existing("\(base)_step_fp16.\(ext)") ?? url)
        }

        public var all: [URL] { Array(Set([encoder, step])).sorted { $0.path < $1.path } }
    }

    let frontend: LogMelFrontend
    private let pieces: [String]
    private let skipIDs: Set<Int>
    private let blankID: Int
    private let durations: [Int]
    private let maxSymbolsPerStep = 10
    let hidden = 640
    /// Runners set by `prepare`, from `CoreMLRunner.shared`: concurrent preparation shares one
    /// load, and each runner serializes its own `run` calls (overlapping calls into one ANE model can hang).
    private let loaded = Mutex(Runners())
    private struct Runners: Sendable {
        var encoder: CoreMLRunner?
        /// Decoder + joint, called step by step through a `CoreMLTransducerStep`.
        var stepper: CoreMLRunner?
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
        descriptor = EngineDescriptor(id: id, languages: id.contains("_en") ? [.en] : [.ru, .en], backend: .coreML,
                                      quantization: quantization,
                                      sizeBytes: assets.all.map(GigaAMRNNTEngine.directorySize).reduce(0, +),
                                      streaming: false)
    }

    static let buckets: [(seconds: Int, frames: Int, function: String)] = [
        (5, 500, "encoder_5s"), (15, 1500, "encoder_15s"), (30, 3000, "encoder_30s"),
    ]

    public func prepare() async throws {
        if loaded.withLock({ $0.encoder == nil }) {
            let encoder = try await CoreMLRunner.shared(url: assets.encoder, computeUnit: encoderUnit,
                                                        only: Set(Self.buckets.map(\.function)),
                                                        cpuBridge: encoderUnit == .neuralEngine && cpuBridge)
            loaded.withLock { $0.encoder = $0.encoder ?? encoder }
        }
        try await prepareStepper()
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: nil)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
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
        guard frames >= 9, let bucket = Self.buckets.first(where: { frames <= $0.frames }) else { return .empty(duration: duration) }

        let start = Timestamp.now()
        let validEncoded = Self.encodedLength(frames)
        // Valid frames first, zero-padded to the bucket; the model masks the padding using `length`.
        let padded = LogMelFrontend.pad(features, mels: 128, frames: frames, to: bucket.frames)
        // An odd count rounded up gives the same masks (every stride-2 stage keeps ceil(n / 2) frames) and stays
        // exact as the fp16 `length` input above 2048.
        let length = Float(frames + frames % 2)
        let out = try await encoder.run(inputs: ["features": (padded, [1, 128, bucket.frames]), "length": ([length], [1])],
                                        output: "encoded", function: bucket.function)
        let encoded = out.values
        let encodedFrames = out.shape[2]
        let encoderMs = start.milliseconds(to: .now())
        try Task.checkCancellation()

        let decodeStart = Timestamp.now()
        let frameCount = min(validEncoded, encodedFrames)
        let rows = Self.rows(encoded, stride: encodedFrames, range: 0..<frameCount, hidden: hidden)
        let step = try CoreMLTransducerStep(runner: stepper)
        var state = try step.initialState(blank: blankID)
        let tokens = try decodeTimed(rows, frames: frameCount, state: &state, step: step).map(\.token)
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
    func decodeTimed(_ rows: [Float16], frames: Int, state: inout CoreMLTransducerStep.State, step: CoreMLTransducerStep) throws
        -> [(token: Int, frame: Int)] {
        var tokens: [(token: Int, frame: Int)] = []
        var t = 0
        var symbols = 0
        while t < frames {
            let out = try step.joint(rows[t * hidden..<(t + 1) * hidden], state)
            let k = out.token
            var advance = durations.isEmpty ? 0 : durations[out.duration ?? 0]
            if k != blankID {
                tokens.append((k, t))
                state = try step.predict(k, state)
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

    private func prepareStepper() async throws {
        guard loaded.withLock({ $0.stepper == nil }) else { return }
        let stepper = try await CoreMLRunner.shared(url: assets.step, computeUnit: .cpu, only: ["decoder", "joint"])
        loaded.withLock { $0.stepper = $0.stepper ?? stepper }
    }
}
