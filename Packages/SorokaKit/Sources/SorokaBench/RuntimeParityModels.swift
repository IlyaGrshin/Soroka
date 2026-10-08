import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

/// `runtime-parity --kind vad|turn`: Core ML vs Core AI for the small models, both loaded in one process
/// (`ModelRuntime.setPreferred` per load; `--model` names the Core AI asset, its `.mlmodelc` sibling must exist).
///   --kind vad  --model <silero_vad_v6_fp32_explicit.aimodel> --manifest a.jsonl,b.jsonl [--limit 20]
///       the clips joined with 1 s of silence, streamed in 32 ms windows: max/mean |Δp|, window decisions at 0.5,
///       speech segments (p > 0.5, gaps < 0.3 s bridged, < 0.25 s dropped) and µs per window
///   --kind turn --model <smart_turn_v3_2_fp16.aimodel> --manifest turn_*.jsonl [--step 1.0]
///       P(turn complete) at every `step` seconds of each clip (the audio up to that point, as the pipeline asks at a
///       pause): max/mean |Δp|, decisions at 0.5 / 0.7 / 0.9, model ms per call
@available(macOS 27, *)
enum RuntimeParityModels {
    static func loaded<T>(_ runtime: ModelRuntime.Kind, _ make: () async throws -> T) async throws -> (T, Double) {
        ModelRuntime.setPreferred(runtime)
        defer { ModelRuntime.setPreferred(nil) }
        if let model = CommandLine.arguments.firstIndex(of: "--model").map({ CommandLine.arguments[$0 + 1] }) {
            print("\(runtime.rawValue): \(ModelRuntime.asset(for: URL(filePath: model)).lastPathComponent)")
        }
        let start = Timestamp.now()
        let value = try await make()
        return (value, start.milliseconds(to: .now()))
    }

    static func items(_ args: Arguments) throws -> [(ManifestItem, URL)] {
        let limit = args.int("limit", default: 1000)
        return try args.require("manifest").split(separator: ",").flatMap { path -> [(ManifestItem, URL)] in
            let url = URL(filePath: String(path))
            return try ManifestItem.load(url).prefix(limit).map { ($0, url) }
        }
    }

    static func percentile(_ values: [Double], _ p: Double) -> Double {
        let sorted = values.sorted()
        return sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(Double(sorted.count) * p))]
    }

    static func write(_ summary: [String: Any], _ args: Arguments, suite: String) throws {
        let dir = try Output.directory(args, suite: suite)
        try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
            .write(to: dir.appending(path: "summary.json"))
        print("→", dir.path)
    }

    // MARK: - Silero VAD

    static func vad(_ args: Arguments) async throws {
        let model = URL(filePath: try args.require("model"))
        let (coreAI, aiLoad) = try await loaded(.coreAI) { try await SileroVAD(modelURL: model) }
        let (coreML, mlLoad) = try await loaded(.coreML) { try await SileroVAD(modelURL: model) }
        var audio = [Float](repeating: 0, count: 16_000)
        let clips = try items(args)
        for (item, manifest) in clips {
            audio += try AudioFileLoader.load(item.audioURL(relativeTo: manifest))
            audio += [Float](repeating: 0, count: 16_000)
        }
        let frame = coreAI.frameSize
        var a: [Float] = [], b: [Float] = []
        var aiTimes: [Double] = [], mlTimes: [Double] = []
        for start in stride(from: 0, to: audio.count - frame, by: frame) {
            let window = Array(audio[start..<start + frame])
            var t = Timestamp.now()
            a.append(try await coreAI.speechProbability(window))
            aiTimes.append(t.milliseconds(to: .now()) * 1000)
            t = Timestamp.now()
            b.append(try await coreML.speechProbability(window))
            mlTimes.append(t.milliseconds(to: .now()) * 1000)
        }
        let diffs = zip(a, b).map { Double(abs($0 - $1)) }
        let sameDecision = zip(a, b).filter { ($0 > 0.5) == ($1 > 0.5) }.count
        let segA = segments(a, frame: frame), segB = segments(b, frame: frame)
        var agree = 0
        for i in a.indices where covered(segA, i * frame) == covered(segB, i * frame) { agree += 1 }
        let shift = segA.count == segB.count
            ? zip(segA, segB).map { max(abs($0.lowerBound - $1.lowerBound), abs($0.upperBound - $1.upperBound)) }.max() ?? 0 : -1
        print(String(format: "load: Core AI %.0f ms, Core ML %.0f ms", aiLoad, mlLoad))
        print(String(format: "%d clips, %.0f s, %d windows: max |Δp| %.2e, mean %.2e; decisions @0.5 equal %d/%d",
                     clips.count, Double(audio.count) / 16_000, a.count, diffs.max() ?? 0,
                     diffs.reduce(0, +) / Double(max(1, diffs.count)), sameDecision, a.count))
        print(String(format: "segments Core AI %d, Core ML %d, identical: %@, max boundary shift %d ms, window agreement %.4f %%",
                     segA.count, segB.count, segA == segB ? "yes" : "no", shift >= 0 ? shift / 16 : -1,
                     100 * Double(agree) / Double(max(1, a.count))))
        print(String(format: "µs per window P50 / P95: Core AI %.1f / %.1f, Core ML %.1f / %.1f", percentile(aiTimes, 0.5),
                     percentile(aiTimes, 0.95), percentile(mlTimes, 0.5), percentile(mlTimes, 0.95)))
        try write(["clips": clips.count, "seconds": Double(audio.count) / 16_000, "windows": a.count,
                   "maxAbsDiff": diffs.max() ?? 0, "meanAbsDiff": diffs.reduce(0, +) / Double(max(1, diffs.count)),
                   "sameDecision": sameDecision, "segments": ["coreai": segA.count, "coreml": segB.count],
                   "segmentsIdentical": segA == segB, "maxShiftMs": shift >= 0 ? shift / 16 : -1,
                   "windowAgreement": Double(agree) / Double(max(1, a.count)),
                   "loadMs": ["coreai": aiLoad, "coreml": mlLoad],
                   "usPerWindow": ["coreai": ["p50": percentile(aiTimes, 0.5), "p95": percentile(aiTimes, 0.95)],
                                   "coreml": ["p50": percentile(mlTimes, 0.5), "p95": percentile(mlTimes, 0.95)]]],
                  args, suite: "runtime-parity-vad")
    }

    /// Speech segments in samples: windows with p > 0.5, gaps under 0.3 s bridged, segments under 0.25 s dropped.
    static func segments(_ probs: [Float], frame: Int) -> [Range<Int>] {
        var out: [Range<Int>] = []
        var start: Int?
        for (i, p) in probs.enumerated() {
            if p > 0.5, start == nil { start = i * frame }
            if p <= 0.5, let s = start {
                out.append(s..<i * frame)
                start = nil
            }
        }
        if let s = start { out.append(s..<probs.count * frame) }
        var merged: [Range<Int>] = []
        for segment in out {
            if let last = merged.last, segment.lowerBound - last.upperBound < 4_800 {
                merged[merged.count - 1] = last.lowerBound..<segment.upperBound
            } else {
                merged.append(segment)
            }
        }
        return merged.filter { $0.count >= 4_000 }
    }

    static func covered(_ segments: [Range<Int>], _ sample: Int) -> Bool { segments.contains { $0.contains(sample) } }

    // MARK: - Encoder functions (Parakeet buckets + streaming window)

    /// `--kind encoder --model <x.aimodel> [--calls 50] [--gap-ms 0]`: warm latency of every function of a multifunction
    /// encoder asset on each runtime (Neural Engine, inputs zero-filled, a mid-length `length`), calls alternating.
    static func encoder(_ args: Arguments) async throws {
        let model = URL(filePath: try args.require("model"))
        let (coreAI, aiLoad) = try await loaded(.coreAI) { try await ModelRuntime.load(url: model, computeUnit: .neuralEngine) }
        let (coreML, mlLoad) = try await loaded(.coreML) { try await ModelRuntime.load(url: model, computeUnit: .neuralEngine) }
        print(String(format: "load: Core AI %.0f ms, Core ML %.0f ms", aiLoad, mlLoad))
        let calls = args.int("calls", default: 50)
        let gap = args.int("gap-ms", default: 0)
        var summary: [String: Any] = ["loadMs": ["coreai": aiLoad, "coreml": mlLoad]]
        for function in coreML.functionNames where coreAI.functionNames.contains(function) {
            var times: [String: [Double]] = ["coreai": [], "coreml": []]
            for _ in 0..<calls {
                for (name, runner) in [("coreai", coreAI), ("coreml", coreML)] {
                    let shape = try await inputShape(runner, function: function)
                    let inputs: [String: (values: [Float], shape: [Int])] = [
                        "features": ([Float](repeating: 0.1, count: shape.reduce(1, *)), shape),
                        "length": ([Float(shape.last! * 3 / 4)], [1]),
                    ]
                    if gap > 0 { try await Task.sleep(for: .milliseconds(gap)) }
                    let start = Timestamp.now()
                    _ = try await runner.run(inputs: inputs, output: "encoded", function: function)
                    times[name]!.append(start.milliseconds(to: .now()))
                }
            }
            let p = times.mapValues { ["p50": percentile($0, 0.5), "p95": percentile($0, 0.95)] }
            summary[function] = p
            print(String(format: "%@: P50 / P95 Core AI %.2f / %.2f ms, Core ML %.2f / %.2f ms", function, p["coreai"]!["p50"]!,
                         p["coreai"]!["p95"]!, p["coreml"]!["p50"]!, p["coreml"]!["p95"]!))
        }
        try write(summary, args, suite: "runtime-parity-encoder")
    }

    /// `features` shape of one function: the static bucket length is in the function name's bucket table.
    static func inputShape(_ runner: any ModelRunner, function: String) async throws -> [Int] {
        let frames: [String: Int] = ["encoder_5s": 500, "encoder_10s": 1000, "encoder_15s": 1500, "encoder_20s": 2000,
                                     "encoder_30s": 3000, "encoder_stream_560ms": 616]
        guard let t = frames[function], let mels = runner.inputShape("features")?[1] else {
            throw SorokaError.invalidModel("\(function): unknown static input")
        }
        return [1, mels, t]
    }

    // MARK: - Smart Turn

    static func turn(_ args: Arguments) async throws {
        let model = URL(filePath: try args.require("model"))
        let unit = EngineFactory.computeUnit(args.string("compute")) ?? .neuralEngine
        let (coreAI, aiLoad) = try await loaded(.coreAI) { try await SmartTurnDetector(modelURL: model, computeUnit: unit) }
        let (coreML, mlLoad) = try await loaded(.coreML) { try await SmartTurnDetector(modelURL: model, computeUnit: unit) }
        let step = Int(args.double("step", default: 1.0) * 16_000)
        var a: [Float] = [], b: [Float] = []
        let clips = try items(args)
        for (item, manifest) in clips {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifest))
            for end in stride(from: step, through: audio.count, by: step) + [audio.count] {
                let prefix = Array(audio[..<end])
                a.append(try await coreAI.completionProbability(prefix))
                b.append(try await coreML.completionProbability(prefix))
            }
        }
        // Warm latency: one clip's last 8 s, `calls` runs alternating runtimes.
        let calls = args.int("calls", default: 200)
        var aiTimes: [Double] = [], mlTimes: [Double] = []
        if let (item, manifest) = clips.first {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifest))
            for _ in 0..<calls {
                var t = Timestamp.now()
                _ = try await coreAI.completionProbability(audio)
                aiTimes.append(t.milliseconds(to: .now()))
                t = Timestamp.now()
                _ = try await coreML.completionProbability(audio)
                mlTimes.append(t.milliseconds(to: .now()))
            }
        }
        let diffs = zip(a, b).map { Double(abs($0 - $1)) }
        var agree: [String: Int] = [:]
        for threshold: Float in [0.5, 0.7, 0.9] {
            agree[String(threshold)] = zip(a, b).filter { ($0 > threshold) == ($1 > threshold) }.count
        }
        print(String(format: "load: Core AI %.0f ms, Core ML %.0f ms", aiLoad, mlLoad))
        print(String(format: "%d clips, %d decisions: max |Δp| %.4f, mean %.5f; equal @0.5 %d, @0.7 %d, @0.9 %d",
                     clips.count, a.count, diffs.max() ?? 0, diffs.reduce(0, +) / Double(max(1, diffs.count)),
                     agree["0.5"]!, agree["0.7"]!, agree["0.9"]!))
        print(String(format: "call (front end + model) P50 / P95 ms: Core AI %.2f / %.2f, Core ML %.2f / %.2f",
                     percentile(aiTimes, 0.5), percentile(aiTimes, 0.95), percentile(mlTimes, 0.5), percentile(mlTimes, 0.95)))
        try write(["clips": clips.count, "decisions": a.count, "maxAbsDiff": diffs.max() ?? 0,
                   "meanAbsDiff": diffs.reduce(0, +) / Double(max(1, diffs.count)), "agree": agree,
                   "loadMs": ["coreai": aiLoad, "coreml": mlLoad],
                   "callMs": ["coreai": ["p50": percentile(aiTimes, 0.5), "p95": percentile(aiTimes, 0.95)],
                              "coreml": ["p50": percentile(mlTimes, 0.5), "p95": percentile(mlTimes, 0.95)]]],
                  args, suite: "runtime-parity-turn")
    }
}
