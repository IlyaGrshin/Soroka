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
        // --functions a,b: only these (e.g. the streaming window at the captions cadence, --gap-ms 560).
        let wanted = args.string("functions").map { Set($0.split(separator: ",").map(String.init)) }
        for function in coreML.functionNames where coreAI.functionNames.contains(function) && wanted?.contains(function) != false {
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

    // MARK: - Nemotron

    /// `--kind diar --dir <nemotron_diar> --file nemotron_diar_very_low_pal6.aimodel --manifest diar_ytru.jsonl
    /// [--limit 4] [--seconds 120] [--chunk-ms 100 --gap-ms 0]`: each file streamed through both runtimes in turn
    /// (order alternates per file), `--chunk-ms` feeds (the tap's 100 ms chunks) with `--gap-ms` idle after each
    /// (live cadence); per-runtime step latency (`diarization.nemotron_step_ms`) and the share of 10 ms frames ×
    /// speakers whose activity (> 0.5) agrees.
    static func diar(_ args: Arguments) async throws {
        let dir = URL(filePath: try args.require("dir"))
        let file = args.string("file", default: "nemotron_diar_very_low_pal6.aimodel")
        let (coreAI, aiLoad) = try await loaded(.coreAI) { try await NemotronDiarizer(directory: dir, file: file, computeUnit: .neuralEngine) }
        let (coreML, mlLoad) = try await loaded(.coreML) { try await NemotronDiarizer(directory: dir, file: file, computeUnit: .neuralEngine) }
        print(String(format: "load: Core AI %.0f ms, Core ML %.0f ms", aiLoad, mlLoad))
        let chunk = Int(args.double("chunk-ms", default: 100) * 16)
        let gap = args.int("gap-ms", default: 0)
        let seconds = args.double("seconds", default: 0)
        var steps: [String: [Double]] = ["coreai": [], "coreml": []]
        var agree = 0, total = 0
        let manifest = URL(filePath: try args.require("manifest"))
        let entries = try String(contentsOf: manifest, encoding: .utf8).split(whereSeparator: \.isNewline)
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .map { try JSONDecoder().decode(DiarizeSuite.Item.self, from: Data($0.utf8)) }
            .prefix(args.int("limit", default: 4))
        for (index, item) in entries.enumerated() {
            var audio = try AudioFileLoader.load(manifest.deletingLastPathComponent().appending(path: item.audio))
            if seconds > 0 { audio = Array(audio.prefix(Int(seconds * 16_000))) }
            var activity: [String: [[Float]]] = [:]
            let order = index % 2 == 0 ? [("coreai", coreAI), ("coreml", coreML)] : [("coreml", coreML), ("coreai", coreAI)]
            for (name, model) in order {
                let stream = try model.makeStream()
                for start in stride(from: 0, to: audio.count, by: chunk) {
                    PerfRecorder.shared.reset()
                    _ = try await stream.feed(Array(audio[start..<min(start + chunk, audio.count)]))
                    if let step = PerfRecorder.shared.snapshot()["diarization.nemotron_step_ms"] { steps[name]!.append(step.max) }
                    if gap > 0 { try await Task.sleep(for: .milliseconds(gap)) }
                }
                _ = try await stream.finish()
                activity[name] = stream.activity
            }
            for (a, b) in zip(activity["coreai"]!, activity["coreml"]!) {
                for (x, y) in zip(a, b) {
                    total += 1
                    if (x > 0.5) == (y > 0.5) { agree += 1 }
                }
            }
            print(String(format: "%@: %.0f s, steps so far Core AI P50 %.2f, Core ML P50 %.2f ms", item.id,
                         Double(audio.count) / 16_000, percentile(steps["coreai"]!, 0.5), percentile(steps["coreml"]!, 0.5)))
        }
        let p = steps.mapValues { ["p50": percentile($0, 0.5), "p95": percentile($0, 0.95), "n": Double($0.count)] }
        print(String(format: "step P50 / P95: Core AI %.2f / %.2f ms, Core ML %.2f / %.2f ms (%d / %d steps); frames agree %.4f %%",
                     p["coreai"]!["p50"]!, p["coreai"]!["p95"]!, p["coreml"]!["p50"]!, p["coreml"]!["p95"]!,
                     steps["coreai"]!.count, steps["coreml"]!.count, 100 * Double(agree) / Double(max(1, total))))
        try write(["loadMs": ["coreai": aiLoad, "coreml": mlLoad], "stepMs": p,
                   "frameAgreement": Double(agree) / Double(max(1, total))], args, suite: "runtime-parity-diar")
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
        // Per call: the detector's own split (`smart_turn.frontend_ms`: Swift features, the same code on both
        // runtimes; `smart_turn.model_ms`: the model call), read back from a recorder reset before each call.
        var parts: [String: [Double]] = [:]
        func split(_ name: String) {
            let snapshot = PerfRecorder.shared.snapshot()
            for part in ["frontend", "model"] {
                if let value = snapshot["smart_turn.\(part)_ms"]?.max { parts["\(name).\(part)", default: []].append(value) }
            }
        }
        if let (item, manifest) = clips.first {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifest))
            for _ in 0..<calls {
                PerfRecorder.shared.reset()
                var t = Timestamp.now()
                _ = try await coreAI.completionProbability(audio)
                aiTimes.append(t.milliseconds(to: .now()))
                split("coreai")
                PerfRecorder.shared.reset()
                t = Timestamp.now()
                _ = try await coreML.completionProbability(audio)
                mlTimes.append(t.milliseconds(to: .now()))
                split("coreml")
            }
        }
        for (key, values) in parts.sorted(by: { $0.key < $1.key }) {
            print(String(format: "  %@ P50 / P95 %.3f / %.3f ms", key, percentile(values, 0.5), percentile(values, 0.95)))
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
                   "partsMs": parts.mapValues { ["p50": percentile($0, 0.5), "p95": percentile($0, 0.95)] },
                   "callMs": ["coreai": ["p50": percentile(aiTimes, 0.5), "p95": percentile(aiTimes, 0.95)],
                              "coreml": ["p50": percentile(mlTimes, 0.5), "p95": percentile(mlTimes, 0.95)]]],
                  args, suite: "runtime-parity-turn")
    }
}
