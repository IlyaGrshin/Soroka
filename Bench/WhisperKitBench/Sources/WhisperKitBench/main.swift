import CoreML
import Foundation
import WhisperKit

/// Transcribes a soroka-bench manifest with WhisperKit and writes hypotheses.jsonl + perf.json in soroka-bench's
/// format (so Bench/scripts/score.py and summarize_duel.py work unchanged).
///   swift run -c release WhisperKitBench <modelFolder> <manifest.jsonl> <outDir> [cpuAndNeuralEngine|cpuAndGPU|cpuOnly]
let args = CommandLine.arguments
guard args.count >= 4 else { print("usage: WhisperKitBench <modelFolder> <manifest> <outDir> [compute]"); exit(1) }
let modelFolder = args[1], manifestURL = URL(filePath: args[2]), outRoot = URL(filePath: args[3])
let compute: MLComputeUnits = switch args.count > 4 ? args[4] : "cpuAndNeuralEngine" {
case "cpuAndGPU": .cpuAndGPU
case "cpuOnly": .cpuOnly
default: .cpuAndNeuralEngine
}

struct Item: Decodable { let id: String; let audio: String; let lang: String; let domain: String?; let ref_text: String?; let ref_punct_text: String? }

func percentile(_ v: [Double], _ p: Double) -> Double {
    let s = v.sorted(); return s.isEmpty ? 0 : s[min(s.count - 1, Int((p / 100 * Double(s.count)).rounded(.up)) - 1)]
}

let items = try String(contentsOf: manifestURL, encoding: .utf8).split(separator: "\n").map {
    try JSONDecoder().decode(Item.self, from: Data($0.utf8))
}
let options = ModelComputeOptions(audioEncoderCompute: compute, textDecoderCompute: compute)
let config = WhisperKitConfig(modelFolder: modelFolder, computeOptions: options, verbose: false, logLevel: .none,
                              prewarm: true, load: true, download: false)
let pipe = try await WhisperKit(config)
let engine = "whisperkit_large_v3_turbo_632MB@coreml:\(compute == .cpuAndNeuralEngine ? "ane" : compute == .cpuAndGPU ? "gpu" : "cpu")"
let size = (try? FileManager.default.subpathsOfDirectory(atPath: modelFolder).reduce(0) { total, p in
    total + ((try? FileManager.default.attributesOfItem(atPath: modelFolder + "/" + p)[.size] as? Int) ?? 0)
}) ?? 0

// Warm-up
_ = try await pipe.transcribe(audioArray: [Float](repeating: 0, count: 16_000))

let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
let out = outRoot.appending(path: "\(stamp)-asr")
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
var lines: [String] = [], times: [Double] = []
for item in items {
    let path = item.audio.hasPrefix("/") ? item.audio : manifestURL.deletingLastPathComponent().appending(path: item.audio).path
    let audio = try AudioProcessor.loadAudioAsFloatArray(fromPath: path)
    let decode = DecodingOptions(task: .transcribe, language: item.lang, usePrefillPrompt: true, detectLanguage: false,
                                 skipSpecialTokens: true, withoutTimestamps: true)
    let start = Date()
    let text = try await pipe.transcribe(audioArray: audio, decodeOptions: decode).map { (r: TranscriptionResult) in r.text }.joined(separator: " ")
        .trimmingCharacters(in: .whitespaces)
    let ms = Date().timeIntervalSince(start) * 1000
    times.append(ms)
    var record: [String: Any] = ["id": item.id, "engine": engine, "lang": item.lang, "hyp": text,
                                 "audio_s": Double(audio.count) / 16_000, "compute_ms": ms]
    record["domain"] = item.domain; record["ref"] = item.ref_text; record["ref_punct"] = item.ref_punct_text
    lines.append(String(decoding: try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .withoutEscapingSlashes]), as: UTF8.self))
}
try lines.joined(separator: "\n").write(to: out.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
let summary: [String: Any] = ["count": times.count, "mean": times.reduce(0, +) / Double(max(times.count, 1)),
                              "p50": percentile(times, 50), "p95": percentile(times, 95), "p99": percentile(times, 99),
                              "min": times.min() ?? 0, "max": times.max() ?? 0]
let perf: [String: Any] = ["suite": "asr", "labels": ["engine": engine, "manifest": manifestURL.lastPathComponent, "size_bytes": String(size)],
                           "metrics": ["asr.segment_ms[\(engine)]": summary]]
try JSONSerialization.data(withJSONObject: perf, options: [.prettyPrinted, .sortedKeys]).write(to: out.appending(path: "perf.json"))
print("\(items.count) items → \(out.path)  p50 \(Int(percentile(times, 50))) ms  p95 \(Int(percentile(times, 95))) ms")
