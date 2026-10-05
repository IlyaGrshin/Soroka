import CoreAI
import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// GigaAM-v3 `e2e_rnnt` (MIT) from `Tools/convert/gigaam/out/e2e_rnnt` (see its `model.json`):
/// encoder buckets `encoder_5s…30s` in `…_fp16_ane.aimodel` on the Neural Engine (padding is masked in-graph, so
/// buckets don't change the result), prediction network + joint from `…_fp16.aimodel` on CPU, greedy RNN-T.
public final class GigaAMRNNTEngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    let encoderURL: URL
    let stepURL: URL
    let encoderUnit: ComputeUnitKind
    private let frontend: LogMelFrontend
    private let pieces: [String]
    private let blankID = 1024
    private let hidden = 320
    private let maxSymbolsPerStep = 10
    private var encoder: CoreAIRunner?
    private var stepper: CoreAIRunner?

    static let buckets: [(seconds: Int, frames: Int, function: String)] = [
        (5, 499, "encoder_5s"), (10, 999, "encoder_10s"), (15, 1499, "encoder_15s"),
        (20, 1999, "encoder_20s"), (30, 2999, "encoder_30s"),
    ]

    /// - Parameter directory: `…/gigaam/out/e2e_rnnt` (contains both assets and the front-end files).
    public init(directory: URL, encoderUnit: ComputeUnitKind = .neuralEngine) throws {
        encoderURL = directory.appending(path: encoderUnit == .neuralEngine ? "gigaam_v3_e2e_rnnt_fp16_ane.aimodel"
                                                                              : "gigaam_v3_e2e_rnnt_fp16.aimodel")
        // 3 MB decoder+joint asset when present (bit-identical to the full fp16 asset's functions).
        let step = directory.appending(path: "gigaam_v3_e2e_rnnt_step_fp16.aimodel")
        stepURL = FileManager.default.fileExists(atPath: step.path) ? step : directory.appending(path: "gigaam_v3_e2e_rnnt_fp16.aimodel")
        self.encoderUnit = encoderUnit
        frontend = try GigaAMEngine.frontend(directory: directory)
        let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: "vocab.json"))) as? [String: Any]
        pieces = vocab?["pieces"] as? [String] ?? []
        descriptor = EngineDescriptor(id: "gigaam_v3_e2e_rnnt", languages: [.ru], backend: .coreAI,
                                      quantization: encoderUnit == .neuralEngine ? "fp16_ane" : "fp16",
                                      sizeBytes: GigaAMEngine.directorySize(encoderURL)
                                          + (encoderURL == stepURL ? 0 : GigaAMEngine.directorySize(stepURL)),
                                      streaming: false)
    }

    public func prepare() async throws {
        if encoder == nil {
            encoder = try await CoreAIRunner(url: encoderURL, computeUnit: encoderUnit,
                                             only: Set(Self.buckets.map(\.function)))
        }
        if stepper == nil { stepper = try await CoreAIRunner(url: stepURL, computeUnit: .cpu, only: ["decoder", "joint"]) }
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: .ru)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        guard let encoder, let stepper else { throw SorokaError.invalidModel("GigaAMRNNTEngine.prepare() not called") }
        let duration = AudioFormat.duration(ofSamples: samples.count)
        let (features, frames) = frontend.features(samples)
        guard frames >= 16 else { return .empty(duration: duration) }
        guard let bucket = Self.buckets.first(where: { frames <= $0.frames }) else {
            // Longer than 30 s: split (dictation/call segments are cut at pauses well before this).
            let half = samples.count / 2
            let a = try await transcribe(Array(samples[..<half]), language: language)
            let b = try await transcribe(Array(samples[half...]), language: language)
            return Transcription(text: [a.text, b.text].filter { !$0.isEmpty }.joined(separator: " "), language: .ru,
                                 audioDuration: duration)
        }
        let start = Timestamp.now()
        var padded = [Float](repeating: 0, count: 64 * bucket.frames)
        for m in 0..<64 {
            padded.replaceSubrange(m * bucket.frames..<m * bucket.frames + frames, with: features[m * frames..<(m + 1) * frames])
        }
        let encoded = try await encoder.run(inputs: ["features": (padded, [1, 64, bucket.frames]), "length": ([Float(frames)], [1])],
                                            output: "encoded", function: bucket.function)
        let stride = encoded.shape[2]
        let valid = min(Self.encodedLength(frames), stride)
        PerfRecorder.shared.record("asr.encoder_ms[\(descriptor.variantKey)]", start.milliseconds(to: .now()))

        // Encoder frames as contiguous float16 rows [T, 320] (encoded is [1, 320, T]).
        var rows = [Float16](repeating: 0, count: valid * hidden)
        for d in 0..<hidden { for t in 0..<valid { rows[t * hidden + d] = Float16(encoded.values[d * stride + t]) } }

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
        for t in 0..<valid {
            let frame = NDArray.copying(Array(rows[t * hidden..<(t + 1) * hidden]), shape: [1, hidden], scalarType: .float16)
            for _ in 0..<maxSymbolsPerStep {
                let logits = try await stepper.call("joint", ["encoder_frame": frame, "decoder_out": decoderOut],
                                                    outputs: ["token_logits"])[0]
                let k = ParakeetEngine.argmax(logits)
                if k == blankID { break }
                tokens.append(k)
                decoderOut = try await predict(k) // state changes only after a non-blank emission
            }
        }
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }
        let text = tokens.filter { $0 > 0 && $0 < pieces.count }.map { pieces[$0] }.joined()
            .replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces)
        return Transcription(text: text, language: .ru, audioDuration: duration)
    }

    /// Two stride-2 subsampling stages: T′ = ((T − 1) / 2 + 1 − 1) / 2 + 1.
    static func encodedLength(_ frames: Int) -> Int { ((frames - 1) / 2 + 1 - 1) / 2 + 1 }
}
