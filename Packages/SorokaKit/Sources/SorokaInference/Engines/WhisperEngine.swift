import CoreAI
import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// Whisper large-v3-turbo (and the RU fine-tune) exported by `Tools/convert/whisper`: three single-function assets
/// `<stem>_<variant>_{encoder,cross_kv,decoder}.aimodel`, explicit KV cache, greedy decoding.
/// Reference baseline for the bench only (not shipped): CPU-only, fixed 30 s window.
public final class WhisperEngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    private let prefix: String
    private let frontend: LogMelFrontend
    private let tokens: [Int: String]
    private let special: [String: Any]
    private let suppress: Set<Int>
    private let beginSuppress: Set<Int>
    private var encoder: CoreAIRunner?
    private var crossKV: CoreAIRunner?
    private var decoder: CoreAIRunner?

    static let layers = 4, heads = 20, maxPositions = 448, headDim = 64, window = 480_000

    /// - Parameter encoderURL: path to `<stem>_<variant>_encoder.aimodel`; siblings are found by suffix.
    public init(encoderURL: URL) throws {
        let directory = encoderURL.deletingLastPathComponent()
        prefix = encoderURL.path.replacingOccurrences(of: "_encoder.aimodel", with: "")
        let config = FrontendConfig(sampleRate: 16_000, nFFT: 400, winLength: 400, hopLength: 160, nMels: 128,
                                    window: "hann", center: true, padMode: "reflect", power: 2, logType: "log10",
                                    logClampMin: 1e-10, logOffset: 0, normalize: "none", validFramesOnly: true)
        frontend = try LogMelFrontend(config: config,
                                      filters: LogMelFrontend.readFloats(directory.appending(path: "mel_filters.f32")))
        special = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appending(path: "special_tokens.json"))) as? [String: Any] ?? [:]
        suppress = Set(special["suppress_tokens"] as? [Int] ?? [])
        beginSuppress = Set(special["begin_suppress_tokens"] as? [Int] ?? [])
        tokens = try Self.loadVocabulary(directory.appending(path: "tokenizer.json"))
        let stem = URL(filePath: prefix).lastPathComponent
        let variant = stem.components(separatedBy: "_").last ?? "unknown"
        let id = stem.replacingOccurrences(of: "_\(variant)", with: "")
        let base = prefix
        let size = ["encoder", "cross_kv", "decoder"].reduce(Int64(0)) {
            $0 + GigaAMEngine.directorySize(URL(filePath: "\(base)_\($1).aimodel"))
        }
        descriptor = EngineDescriptor(id: id, languages: [.ru, .en], backend: .coreAI, quantization: variant,
                                      sizeBytes: size, streaming: false)
    }

    public func prepare() async throws {
        encoder = try await CoreAIRunner(url: URL(filePath: "\(prefix)_encoder.aimodel"), computeUnit: .cpu)
        crossKV = try await CoreAIRunner(url: URL(filePath: "\(prefix)_cross_kv.aimodel"), computeUnit: .cpu)
        decoder = try await CoreAIRunner(url: URL(filePath: "\(prefix)_decoder.aimodel"), computeUnit: .cpu)
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: .en)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        guard let encoder, let crossKV, let decoder else { throw SorokaError.invalidModel("WhisperEngine.prepare() not called") }
        let duration = AudioFormat.duration(ofSamples: samples.count)
        if samples.count > Self.window {
            var parts: [Transcription] = []
            var start = 0
            while start < samples.count {
                let end = min(start + Self.window, samples.count)
                parts.append(try await transcribe(Array(samples[start..<end]), language: language))
                start = end
            }
            return Transcription(text: parts.map(\.text).joined(separator: " "), language: language, audioDuration: duration)
        }
        let start = Timestamp.now()
        let features = logMel(samples)
        let hidden = try await encoder.call("main", ["input_features": NDArray(scalars: features.map(Float16.init),
                                                                                shape: [1, 128, 3000])],
                                            outputs: ["encoder_hidden_states"])[0]
        let cross = try await crossKV.call("main", ["encoder_hidden_states": hidden], outputs: ["cross_k", "cross_v"])

        let lang = language ?? .ru
        let prompt = (special["prompt_\(lang.rawValue)"] as? [Int]) ?? []
        let eot = special["eot"] as? Int ?? 50257
        var kCache = [Float16](repeating: 0, count: Self.layers * Self.heads * Self.maxPositions * Self.headDim)
        var vCache = kCache
        var output: [Int] = []
        var next = 0
        var position = 0
        let cacheShape = [Self.layers, Self.heads, Self.maxPositions, Self.headDim]
        while position < Self.maxPositions {
            let token = position < prompt.count ? prompt[position] : next
            let out = try await decoder.call("main", [
                "input_ids": NDArray(scalars: [Int32(token)], shape: [1, 1]),
                "position_ids": NDArray(scalars: [Int32(position)], shape: [1, 1]),
                "cross_k": cross[0], "cross_v": cross[1],
                "k_cache": NDArray(scalars: kCache, shape: cacheShape), "v_cache": NDArray(scalars: vCache, shape: cacheShape),
            ], outputs: ["logits", "new_k", "new_v"])
            // Write this position's K/V rows: new_k [L, H, 1, Dh] → cache[:, :, p, :].
            for (array, isKey) in [(out[1], true), (out[2], false)] {
                array.view(as: Float16.self).withUnsafePointer { p, _, _ in
                    for lh in 0..<(Self.layers * Self.heads) {
                        let dst = (lh * Self.maxPositions + position) * Self.headDim
                        for d in 0..<Self.headDim {
                            if isKey { kCache[dst + d] = p[lh * Self.headDim + d] } else { vCache[dst + d] = p[lh * Self.headDim + d] }
                        }
                    }
                }
            }
            position += 1
            if position < prompt.count { continue }
            next = argmax(out[0], first: output.isEmpty)
            if next == eot { break }
            output.append(next)
        }
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }
        return Transcription(text: decode(output), language: lang, audioDuration: duration)
    }

    /// Whisper log-mel: fixed 30 s window, log10, dynamic range clamp (max − 8), (x + 4) / 4.
    private func logMel(_ samples: [Float]) -> [Float] {
        var padded = Array(samples.prefix(Self.window))
        padded += [Float](repeating: 0, count: Self.window - padded.count)
        var (values, _) = frontend.features(padded)
        let floor = (values.max() ?? 0) - 8
        for i in values.indices { values[i] = (Swift.max(values[i], floor) + 4) / 4 }
        return values
    }

    private func argmax(_ logits: NDArray, first: Bool) -> Int {
        logits.view(as: Float16.self).withUnsafePointer { p, _, _ in
            var best = -1
            var bestValue = -Float16.infinity
            for i in 0..<(special["vocab_size"] as? Int ?? 51866) {
                if suppress.contains(i) || (first && beginSuppress.contains(i)) { continue }
                if p[i] > bestValue { bestValue = p[i]; best = i }
            }
            return best
        }
    }

    /// GPT-2 byte-level BPE decoding: tokens → unicode-mapped bytes → UTF-8.
    private func decode(_ ids: [Int]) -> String {
        let eot = special["eot"] as? Int ?? 50257
        let joined = ids.filter { $0 < eot }.compactMap { tokens[$0] }.joined()
        let bytes = joined.unicodeScalars.compactMap { Self.byteDecoder[$0] }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespaces)
    }

    static func loadVocabulary(_ url: URL) throws -> [Int: String] {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        let vocab = (json?["model"] as? [String: Any])?["vocab"] as? [String: Int] ?? [:]
        var out: [Int: String] = [:]
        for (piece, id) in vocab { out[id] = piece }
        return out
    }

    /// Inverse of GPT-2 `bytes_to_unicode`.
    static let byteDecoder: [Unicode.Scalar: UInt8] = {
        var bytes = Array(33...126) + Array(161...172) + Array(174...255)
        var chars = bytes
        var n = 0
        for b in 0..<256 where !bytes.contains(b) {
            bytes.append(b)
            chars.append(256 + n)
            n += 1
        }
        var map: [Unicode.Scalar: UInt8] = [:]
        for (b, c) in zip(bytes, chars) { map[Unicode.Scalar(UInt32(c))!] = UInt8(b) }
        return map
    }()
}
