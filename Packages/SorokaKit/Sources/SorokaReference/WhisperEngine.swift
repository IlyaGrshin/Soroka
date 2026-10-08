import CoreAI
import Foundation
import SorokaInference
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// Whisper large-v3-turbo (and the RU fine-tune) exported by `Tools/convert/whisper`: three single-function assets
/// `<stem>_<variant>_{encoder,cross_kv,decoder}.aimodel`, explicit KV cache, greedy decoding.
/// Reference baseline for the bench only (not shipped): CPU-only, fixed 30 s window.
@available(macOS 27, *)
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

    /// Compute unit for the encoder (static [1, 128, 3000] input → ANE-eligible); decoder and cross-KV stay on CPU.
    public let encoderUnit: ComputeUnitKind

    /// - Parameter encoderURL: path to `<stem>_<variant>_encoder.aimodel`; siblings are found by suffix.
    public init(encoderURL: URL, encoderUnit: ComputeUnitKind = .cpu) throws {
        self.encoderUnit = encoderUnit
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
        encoder = try await CoreAIRunner(url: URL(filePath: "\(prefix)_encoder.aimodel"), computeUnit: encoderUnit)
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
        let key = descriptor.variantKey
        PerfRecorder.shared.record("whisper.frontend_ms[\(key)]", start.milliseconds(to: .now()))
        let encStart = Timestamp.now()
        let hidden = try await encoder.call("main", ["input_features": NDArray.copying(features.map(Float16.init),
                                                                                       shape: [1, 128, 3000], scalarType: .float16)],
                                            outputs: ["encoder_hidden_states"])[0]
        PerfRecorder.shared.record("whisper.encoder_ms[\(key)]", encStart.milliseconds(to: .now()))
        let crossStart = Timestamp.now()
        let cross = try await crossKV.call("main", ["encoder_hidden_states": hidden], outputs: ["cross_k", "cross_v"])
        PerfRecorder.shared.record("whisper.cross_kv_ms[\(key)]", crossStart.milliseconds(to: .now()))

        let lang = language ?? .ru
        let prompt = (special["prompt_\(lang.rawValue)"] as? [Int]) ?? []
        let eot = special["eot"] as? Int ?? 50257
        let cacheShape = [Self.layers, Self.heads, Self.maxPositions, Self.headDim]
        // KV cache lives in two persistent NDArrays; each step writes only its own position's rows.
        // Stale rows beyond the current position are masked by the model, so no clearing is needed.
        var kCache = NDArray(shape: cacheShape, scalarType: .float16)
        var vCache = NDArray(shape: cacheShape, scalarType: .float16)
        var output: [Int] = []
        var next = 0
        var position = 0
        while position < Self.maxPositions {
            let token = position < prompt.count ? prompt[position] : next
            let t1 = Timestamp.now()
            let out = try await decoder.call("main", [
                "input_ids": NDArray(scalars: [Int32(token)], shape: [1, 1]),
                "position_ids": NDArray(scalars: [Int32(position)], shape: [1, 1]),
                "cross_k": cross[0], "cross_v": cross[1], "k_cache": kCache, "v_cache": vCache,
            ], outputs: ["logits", "new_k", "new_v"])
            PerfRecorder.shared.record("whisper.decoder_call_ms[\(key)]", t1.milliseconds(to: .now()))
            Self.writeRow(out[1], into: &kCache, position: position)
            Self.writeRow(out[2], into: &vCache, position: position)
            position += 1
            if position < prompt.count { continue }
            next = argmax(out[0], first: output.isEmpty)
            if next == eot { break }
            output.append(next)
            // Greedy decoding has no repetition guard: stop runaway loops (same 1–4-gram repeated ≥ 8 times).
            if Self.isLooping(output) { output = Self.trimLoop(output); break }
        }
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }
        return Transcription(text: decode(output), language: lang, audioDuration: duration)
    }

    /// new_k/new_v [L, H, 1, Dh] → cache[:, :, position, :] in place.
    static func writeRow(_ row: NDArray, into cache: inout NDArray, position: Int) {
        row.view(as: Float16.self).withUnsafePointer { src, _, _ in
            let view = cache.mutableView(as: Float16.self)
            guard var span = view.contiguousElements else { return }
            span.withUnsafeMutableBufferPointer { dst in
                for lh in 0..<(layers * heads) {
                    (dst.baseAddress! + (lh * maxPositions + position) * headDim)
                        .update(from: src + lh * headDim, count: headDim)
                }
            }
        }
    }

    static func isLooping(_ tokens: [Int]) -> Bool {
        for n in 1...4 where tokens.count >= n * 8 {
            let tail = Array(tokens.suffix(n * 8))
            if (1..<8).allSatisfy({ Array(tail[($0 * n)..<($0 * n + n)]) == Array(tail[0..<n]) }) { return true }
        }
        return false
    }

    /// Keeps the first occurrence of the repeated n-gram.
    static func trimLoop(_ tokens: [Int]) -> [Int] {
        for n in 1...4 where tokens.count >= n * 8 {
            let unit = Array(tokens.suffix(n))
            var end = tokens.count
            while end - n >= 0, Array(tokens[(end - n)..<end]) == unit { end -= n }
            return Array(tokens[..<end]) + unit
        }
        return tokens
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
