import CTinyASR
import Darwin
import Foundation
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// Telegram's TinyASR (Apache 2.0, `Vendor/CTinyASR.xcframework`, `Tools/build_tinyasr.sh`): int4 Zipformer
/// transducers of 30–40 MB, one file for a few languages, on the CPU. It has its own runtime, so nothing compiles for
/// the Neural Engine and a cold load takes well under a second. One instance recognizes one language of the file.
/// Every call decodes with full context (the library's file pass, beam 4), like the other offline engines.
public final class TinyASREngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    public let language: Language
    let modelURL: URL
    let vadURL: URL
    /// The library blocks its caller and its objects are not thread-safe: every use of `models` runs here.
    private let queue = DispatchQueue(label: "com.grshn.soroka.tinyasr", qos: .userInitiated)
    /// Confined to `queue`.
    private var models: OpaquePointer?

    /// `modelURL`: an unpacked `.tzf`; `vadURL`: Silero's ONNX file, by default `silero_vad.onnx` next to the model.
    public init(modelURL: URL, language: Language, vadURL: URL? = nil) {
        self.modelURL = modelURL
        self.language = language
        self.vadURL = vadURL ?? modelURL.deletingLastPathComponent().appending(path: "silero_vad.onnx")
        let size = (try? FileManager.default.attributesOfItem(atPath: modelURL.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
        descriptor = EngineDescriptor(id: "tinyasr_" + modelURL.deletingPathExtension().lastPathComponent,
                                      languages: [language], backend: .tinyASR, quantization: "int4", sizeBytes: size,
                                      streaming: false)
    }

    deinit { tinyasr_free(models) } // no call is running: each one holds the engine

    public func prepare() async throws {
        try await onQueue { try self.load() }
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: nil)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    /// `language` is ignored: the instance has one (a wrong hint must not fail a dictation).
    public func transcribe(_ samples: [Float], language _: Language?) async throws -> Transcription {
        let duration = AudioFormat.duration(ofSamples: samples.count)
        guard !samples.isEmpty else { return .empty(duration: duration) }
        try Task.checkCancellation()
        let start = Timestamp.now()
        let words = try await onQueue { try self.decode(Self.conditioned(samples)) }
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        DevProbe.asrCompute(encoderMs: elapsed, decoderMs: 0)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }
        let text = Self.text(words)
        return Transcription(text: self.language == .uz ? UzbekLatin.official(text) : text, language: language, audioDuration: duration)
    }

    // MARK: Library calls (on `queue`)

    private func onQueue<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            queue.async { continuation.resume(with: Result(catching: work)) }
        }
    }

    private func load() throws {
        guard models == nil else { return }
        for url in [modelURL, vadURL] where !FileManager.default.fileExists(atPath: url.path) {
            throw SorokaError.modelNotFound(url.lastPathComponent)
        }
        let start = Timestamp.now()
        var error = [CChar](repeating: 0, count: 512)
        guard let loaded = tinyasr_load_file(modelURL.path, vadURL.path, &error, error.count) else {
            throw SorokaError.invalidModel("\(modelURL.lastPathComponent): \(Self.message(error))")
        }
        tinyasr_set_threads(loaded, Self.threads)
        models = loaded
        PerfRecorder.shared.record("model.load_ms[\(descriptor.variantKey)]", start.milliseconds(to: .now()))
    }

    private func decode(_ samples: [Float]) throws -> [Word] {
        guard let models else { throw SorokaError.invalidModel("TinyASREngine.prepare() not called") }
        var error = [CChar](repeating: 0, count: 512)
        guard let file = tinyasr_file_new(models, language.tinyASRCode, 0, &error, error.count) else {
            throw SorokaError.invalidModel("\(modelURL.lastPathComponent): \(Self.message(error))")
        }
        defer { tinyasr_file_free(file) }
        tinyasr_file_push(file, samples, samples.count)
        tinyasr_file_finish(file)
        var words: [Word] = []
        while let piece = tinyasr_file_next(file) {
            words += try Self.words(json: Data(bytes: piece, count: strlen(piece)))
        }
        return words
    }

    /// The performance cores, at most 4 (more gave the authors nothing on Apple silicon).
    private static let threads: UInt32 = {
        var count: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("hw.perflevel0.physicalcpu", &count, &size, nil, 0) == 0 else { return 1 }
        return UInt32(min(max(count, 1), 4))
    }()

    private static func message(_ buffer: [CChar]) -> String {
        String(decoding: buffer.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
    }

    // MARK: Input level

    static let targetPeak: Float = 0.5
    /// 40 dB: speech from across a room is recovered, digital near-silence stays quiet.
    static let maxGain: Float = 100
    /// Silence around the clip: 0.2 s.
    static let padding = 3_200

    /// Quiet audio brought up to `targetPeak` with a little silence around it: the library's own speech detector drops
    /// quiet speech and words that touch the edges of a clip (WER at −30 dB 9.7 → 5.7, Golos farfield 23.9 → 15.0).
    static func conditioned(_ samples: [Float]) -> [Float] {
        let peak = samples.reduce(0) { max($0, abs($1)) }
        let gain = peak > 0 ? min(max(targetPeak / peak, 1), maxGain) : 1
        let silence = [Float](repeating: 0, count: padding)
        return silence + samples.map { $0 * gain } + silence
    }

    // MARK: Words

    /// `{"text", "start", "end"}`, plus `"join": true` when no space goes before the word.
    struct Word: Decodable, Equatable {
        var text: String
        var join: Bool?
    }

    static func words(json: Data) throws -> [Word] { try JSONDecoder().decode([Word].self, from: json) }

    static func text(_ words: [Word]) -> String {
        words.reduce(into: "") { text, word in
            if !text.isEmpty, word.join != true { text += " " }
            text += word.text
        }
    }
}
