import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

/// Core ML vs Core AI on the same audio in one process (macOS 26 path check, GigaAM e2e_rnnt):
/// encoder outputs per clip (mean / max |Δ|, per-frame cosine), transcripts (identical or not), decode time per
/// utterance (`asr.decode_ms`, hybrid decoder: Swift joint + model LSTM step) and warm encoder latency per bucket.
///   soroka-bench runtime-parity --model <dir with both …_fp16_ane.aimodel and …_fp16_ane.mlmodelc> --step-dir <fused>
///                               --manifest … [--limit 100] [--calls 50] --out dir
/// The Core ML engine loads with the CPU bridge off, so its first load includes the ANE compile (one at a time).
/// Other models: `--kind vad|turn|diar|parakeet` (`RuntimeParityModels`).
@available(macOS 27, *)
enum RuntimeParitySuite {
    struct Clip: Codable {
        var id: String
        var function: String
        var meanAbsDiff: Double
        var maxAbsDiff: Double
        var cosineMean: Double
        var cosineMin: Double
        var sameText: Bool
        var coreAI: String
        var coreML: String
    }

    static func run(_ args: Arguments) async throws {
        switch args.string("kind", default: "gigaam") {
        case "vad": return try await RuntimeParityModels.vad(args)
        case "turn": return try await RuntimeParityModels.turn(args)
        case "encoder": return try await RuntimeParityModels.encoder(args)
        case "diar": return try await RuntimeParityModels.diar(args)
        default: break
        }
        let manifestURL = try ManifestItem.resolve(args.require("manifest"))
        let items = Array(try ManifestItem.load(manifestURL).prefix(args.int("limit", default: 100)))
        let directory = URL(filePath: try args.require("model"))
        let stepDirectory = args.string("step-dir").map { URL(filePath: $0) }
        func engine(_ runtime: ModelRuntime.Kind) async throws -> (GigaAMRNNTEngine, Double) {
            ModelRuntime.setPreferred(runtime)
            defer { ModelRuntime.setPreferred(nil) }
            let engine = try GigaAMRNNTEngine(directory: directory, stepDirectory: stepDirectory)
            engine.cpuBridgeAfter = nil
            let start = Timestamp.now()
            try await engine.prepare()
            return (engine, start.milliseconds(to: .now()))
        }
        let (coreAI, coreAILoad) = try await engine(.coreAI)
        let (coreML, coreMLLoad) = try await engine(.coreML)
        print(String(format: "prepare: Core AI %.0f ms (%@), Core ML %.0f ms (%@)", coreAILoad, coreAI.descriptor.variantKey,
                     coreMLLoad, coreML.descriptor.variantKey))
        PerfRecorder.shared.reset()

        var clips: [Clip] = []
        var longest: [String: [Float]] = [:]
        for item in items {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            guard let a = try await coreAI.encoderOutput(audio), let b = try await coreML.encoderOutput(audio) else { continue }
            let stride = a.shape[2], valid = min(a.valid, b.valid)
            var sum = 0.0, maxDiff = 0.0, cosines: [Double] = []
            for t in 0..<valid {
                var dot = 0.0, na = 0.0, nb = 0.0
                for d in 0..<a.shape[1] {
                    let x = Double(a.values[d * stride + t]), y = Double(b.values[d * stride + t])
                    dot += x * y
                    na += x * x
                    nb += y * y
                    sum += abs(x - y)
                    maxDiff = max(maxDiff, abs(x - y))
                }
                cosines.append(dot / max(1e-12, (na * nb).squareRoot()))
            }
            let textA = try await coreAI.transcribe(audio, language: .ru).text
            let textB = try await coreML.transcribe(audio, language: .ru).text
            clips.append(Clip(id: item.id, function: a.function, meanAbsDiff: sum / Double(max(1, valid * a.shape[1])),
                              maxAbsDiff: maxDiff, cosineMean: cosines.reduce(0, +) / Double(max(1, cosines.count)),
                              cosineMin: cosines.min() ?? 0, sameText: textA == textB, coreAI: textA, coreML: textB))
            if audio.count > longest[a.function]?.count ?? -1 { longest[a.function] = audio }
        }
        let same = clips.filter(\.sameText).count
        let mean = clips.map(\.meanAbsDiff).reduce(0, +) / Double(max(1, clips.count))
        let cosine = clips.map(\.cosineMean).reduce(0, +) / Double(max(1, clips.count))
        print(String(format: "%d clips: transcripts identical %d/%d, encoder mean |Δ| %.4f (max %.3f), cosine mean %.5f (min %.4f)",
                     clips.count, same, clips.count, mean, clips.map(\.maxAbsDiff).max() ?? 0, cosine,
                     clips.map(\.cosineMin).min() ?? 0))
        let decode = PerfRecorder.shared.snapshot()

        // Warm encoder latency per bucket (the longest clip of each bucket, `calls` runs each, alternating runtimes).
        let calls = args.int("calls", default: 50)
        let gap = args.int("gap-ms", default: 0)
        let utility = args.string("priority") == "utility"
        // --transcribe 1: time whole recognitions (encoder + decoder steps) instead of encoder calls.
        let transcribe = args.int("transcribe", default: 0) == 1
        var latency: [String: [String: Double]] = [:]
        for (function, audio) in longest.sorted(by: { $0.key < $1.key }) {
            var times: [String: [Double]] = ["coreai": [], "coreml": []]
            for _ in 0..<calls {
                for (name, engine) in [("coreai", coreAI), ("coreml", coreML)] {
                    // --gap-ms: idle time before each call (dictation passes come every ~0.3 s, not back to back).
                    if gap > 0 { try await Task.sleep(for: .milliseconds(gap)) }
                    let start = Timestamp.now()
                    // --priority utility: as the live partial passes run (DictationPipeline), not as the caller.
                    if transcribe {
                        _ = try await engine.transcribe(audio, language: .ru)
                    } else if utility {
                        _ = try await Task(priority: .utility) { try await engine.encoderOutput(audio) }.value
                    } else {
                        _ = try await engine.encoderOutput(audio)
                    }
                    times[name]!.append(start.milliseconds(to: .now()))
                }
            }
            for (name, values) in times {
                let sorted = values.sorted()
                latency["\(function).\(name)"] = ["p50": sorted[sorted.count / 2], "p95": sorted[sorted.count * 95 / 100]]
            }
            print(String(format: "%@: encoder P50 Core AI %.2f ms, Core ML %.2f ms (P95 %.2f / %.2f)", function,
                         latency["\(function).coreai"]!["p50"]!, latency["\(function).coreml"]!["p50"]!,
                         latency["\(function).coreai"]!["p95"]!, latency["\(function).coreml"]!["p95"]!))
        }
        Output.printSummary(decode.filter { $0.key.hasPrefix("asr.decode_ms") || $0.key.hasPrefix("asr.encoder_ms") })

        let dir = try Output.directory(args, suite: "runtime-parity")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes, .prettyPrinted]
        try encoder.encode(clips).write(to: dir.appending(path: "clips.json"))
        let summary: [String: Any] = [
            "clips": clips.count, "sameText": same, "encoderMeanAbsDiff": mean, "cosineMean": cosine,
            "prepareMs": ["coreai": coreAILoad, "coreml": coreMLLoad], "encoderLatencyMs": latency,
            "decodeMs": decode.filter { $0.key.hasPrefix("asr.decode_ms") }.mapValues { ["p50": $0.p50, "p95": $0.p95, "n": Double($0.count)] },
        ]
        try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys]).write(to: dir.appending(path: "summary.json"))
        print("→", dir.path)
    }
}
