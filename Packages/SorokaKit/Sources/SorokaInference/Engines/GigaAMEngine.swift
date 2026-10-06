import CoreAI
import Foundation
import SorokaCore
import SorokaMetrics
import Synchronization

/// GigaAM-v3 (Sber, MIT) CTC models exported to Core AI by `Tools/convert/gigaam`.
/// Model directory layout: `<name>.aimodel`, `frontend.json`, `mel_filters.f32`, `vocab.json`.
public final class GigaAMEngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    public let modelURL: URL
    public let computeUnit: ComputeUnitKind?
    public var expectFrequentReshapes = false

    /// Encoder subsampling factor: one output frame per `stride` feature frames.
    public let stride: Int
    public let inputName: String
    public let outputName: String

    private let frontend: LogMelFrontend
    private let decoder: CTCGreedyDecoder
    /// Set by `prepare()`; shared with other engines on the same asset (`CoreAIRunner.shared`, which also serializes
    /// its `run` calls).
    private let loaded = Mutex<CoreAIRunner?>(nil)

    public init(modelURL: URL, quantization: String, stride: Int = 4, inputName: String = "features",
                outputName: String = "logits", computeUnit: ComputeUnitKind? = nil) throws {
        let directory = modelURL.deletingLastPathComponent()
        self.modelURL = modelURL
        self.stride = stride
        self.inputName = inputName
        self.outputName = outputName
        self.computeUnit = computeUnit
        self.frontend = try Self.frontend(directory: directory)
        let hop = Double(frontend.config.hopLength) / Double(frontend.config.sampleRate)
        self.decoder = CTCGreedyDecoder(vocabulary: try Vocabulary(url: directory.appending(path: "vocab.json")),
                                        frameDuration: hop * Double(stride))
        self.descriptor = EngineDescriptor(
            id: "gigaam_v3_e2e_ctc", languages: [.ru], backend: .coreAI, quantization: quantization,
            sizeBytes: Self.directorySize(modelURL), streaming: false)
    }

    public func prepare() async throws {
        if loaded.withLock({ $0 == nil }) {
            let only = ProcessInfo.processInfo.environment["SOROKA_ONLY_FUNCS"].map { Set($0.split(separator: ",").map(String.init)) }
            let runner = try await CoreAIRunner.shared(url: modelURL, computeUnit: computeUnit,
                                                       expectFrequentReshapes: expectFrequentReshapes, only: only)
            loaded.withLock { $0 = $0 ?? runner }
            if ProcessInfo.processInfo.environment["SOROKA_DEBUG"] != nil { print("runner loaded:", runner.functionNames) }
        }
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: .ru)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        guard let runner = loaded.withLock({ $0 }) else { throw SorokaError.invalidModel("GigaAMEngine.prepare() not called") }
        let rate = frontend.config.sampleRate
        let duration = Double(samples.count) / Double(rate)
        let buckets = staticBuckets(runner)
        if let maxBucket = buckets.last, samples.count > maxBucket.seconds * rate {
            // Longer than the largest static shape: split (dictation segments are cut at pauses well before this).
            var parts: [Transcription] = []
            var start = 0
            while start < samples.count {
                let end = min(start + maxBucket.seconds * rate, samples.count)
                parts.append(try await transcribe(Array(samples[start..<end]), language: language))
                start = end
            }
            return Transcription(text: parts.map(\.text).filter { !$0.isEmpty }.joined(separator: " "),
                                 language: .ru, words: parts.flatMap(\.words), audioDuration: duration)
        }
        // Static-shape asset (ANE): pad audio to the smallest bucket that fits and call `main_sN`.
        // Dynamic asset: pad to a 0.5 s grid so the set of shapes (and reusable output buffers) stays small.
        let bucket = buckets.first { samples.count <= $0.seconds * rate }
        let target = bucket.map { $0.seconds * rate } ?? (samples.count + (rate / 2 - samples.count % (rate / 2)) % (rate / 2))
        let padded = samples + [Float](repeating: 0, count: target - samples.count)
        let (features, frames) = frontend.features(padded)
        guard frames > 0 else { return .empty(duration: duration) }

        let start = Timestamp.now()
        let (logits, shape) = try await runner.run(
            inputs: [inputName: (features, [1, frontend.config.nMels, frames])], output: outputName,
            function: bucket?.function)
        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        DevProbe.asrCompute(encoderMs: elapsed, decoderMs: 0)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }

        let outFrames = shape[shape.count - 2]
        let vocab = shape[shape.count - 1]
        let decoded = logits.withUnsafeBufferPointer { decoder.decode(logits: $0, frames: outFrames, vocabSize: vocab) }
        return Transcription(text: decoded.text, language: .ru, words: decoded.words, audioDuration: duration)
    }

    /// `main_s5`, `main_s10`, … → sorted (seconds, function) pairs; empty for dynamic-shape assets.
    func staticBuckets(_ runner: CoreAIRunner) -> [(seconds: Int, function: String)] {
        runner.functionNames.compactMap { name in
            guard name.hasPrefix("main_s"), let s = Int(name.dropFirst(6)) else { return nil }
            return (s, name)
        }.sorted { $0.seconds < $1.seconds }
    }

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
}
