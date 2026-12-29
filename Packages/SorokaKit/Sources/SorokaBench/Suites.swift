import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaPipelines
import SorokaText

enum Output {
    static func directory(_ args: Arguments, suite: String) throws -> URL {
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let base = URL(filePath: args.string("out", default: "Bench/results"))
        let dir = base.appending(path: "\(stamp)-\(suite)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func environment(_ args: Arguments) -> RunEnvironment {
        RunEnvironment.current(gitSHA: args.string("sha") ?? ProcessInfo.processInfo.environment["GIT_SHA"] ?? "unknown")
    }

    static func printSummary(_ metrics: [String: LatencyHistogram.Summary]) {
        for key in metrics.keys.sorted() {
            let m = metrics[key]!
            print(String(format: "  %-52@ n=%4d  p50=%8.2f  p95=%8.2f  max=%8.2f", key as NSString, m.count, m.p50, m.p95, m.max))
        }
    }

    /// Writes `hypotheses.jsonl` (when given) and `perf.json` (PerfRecorder's snapshot) into `dir`, prints
    /// "<n> items → dir" (when `itemCount` is given) and the metric summary.
    static func finish(_ dir: URL, suite: String, _ args: Arguments, labels: [String: String] = [:],
                       hypotheses: [String]? = nil, itemCount: Int? = nil) throws {
        if let hypotheses {
            try hypotheses.joined(separator: "\n").write(to: dir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        }
        let report = PerfReport(suite: suite, environment: environment(args), labels: labels,
                                metrics: PerfRecorder.shared.snapshot())
        try report.write(to: dir.appending(path: "perf.json"))
        if let itemCount { print("\(itemCount) items → \(dir.path)") }
        printSummary(report.metrics)
    }
}

/// Accuracy + throughput: transcribe every manifest item once (after warm-up), dump hypotheses.
enum ASRSuite {
    static func run(_ args: Arguments) async throws {
        let manifestURL = try ManifestItem.resolve(args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        let engine = try EngineFactory.make(args)
        try await engine.prepare()
        PerfRecorder.shared.reset()

        let dir = try Output.directory(args, suite: "asr")
        let replacements = try BenchVocabulary.replacements(args)
        var lines: [String] = []
        for (index, item) in items.enumerated() {
            var audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            // --pad <s>: silence before and after each clip (system recognizers drop speech at clip edges).
            let pad = [Float](repeating: 0, count: Int(args.double("pad", default: 0) * AudioFormat.sampleRate))
            if !pad.isEmpty { audio = pad + audio + pad }
            // --normalize <peak>: scale each clip to this peak (Golos farfield is ≈ -54 dBFS RMS).
            if let target = args.string("normalize").flatMap(Float.init), let peak = audio.map(abs).max(), peak > 0 {
                audio = audio.map { $0 * target / peak }
            }
            let start = Timestamp.now()
            // --empty-on-error: a failed item scores as an empty hypothesis instead of aborting the run
            // (Apple DictationTranscriber throws RecogFailed on some Golos clips).
            let result: Transcription
            do { result = try await engine.transcribe(audio, language: item.lang) } catch where args.flag("empty-on-error") {
                print("[\(item.id)] error: \(error)")
                result = Transcription(text: "", language: item.lang, audioDuration: AudioFormat.duration(ofSamples: audio.count))
            }
            let ms = start.milliseconds(to: .now())
            let record = HypothesisRecord(id: item.id, engine: engine.descriptor.variantKey, lang: item.lang,
                                          domain: item.domain, hyp: BenchVocabulary.apply(replacements, to: result.text), ref: item.refText,
                                          refPunct: item.refPunctText, audioSeconds: result.audioDuration, computeMs: ms)
            lines.append(try record.jsonLine())
            if args.flag("verbose") || index < 3 { print("[\(item.id)] \(record.hyp)") }
        }
        try Output.finish(dir, suite: "asr", args,
                          labels: ["engine": engine.descriptor.variantKey, "manifest": manifestURL.lastPathComponent,
                                   "size_bytes": String(engine.descriptor.sizeBytes)],
                          hypotheses: lines, itemCount: items.count)
    }
}

/// Critical-path latency of push-to-talk with real-time audio replay.
/// Simulates: Fn down → audio plays in real time → Fn up right after the last sample → text ready.
enum DictationPerfSuite {
    static func run(_ args: Arguments) async throws {
        let manifestURL = try ManifestItem.resolve(args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        let engine = try EngineFactory.make(args)
        try await engine.prepare()
        let repeats = args.int("repeat", default: 10)
        let warmup = args.int("warmup", default: 2)
        let incremental = !args.flag("no-incremental")
        // --vad energy|<path to Silero explicit-state .mlmodelc> (default: energy)
        let vad: any VoiceActivityDetector = try await {
            if let path = args.string("vad"), path != "energy" { return try await SileroVAD(modelURL: URL(filePath: path)) }
            return EnergyVAD()
        }()
        // --smart-turn <smart_turn_v3_2_fp16.mlmodelc> [--turn-compute ane|cpu] [--turn-threshold 0.7]
        // [--turn-pause 0.2] [--incomplete-pause 0.35]: semantic end-of-utterance commits (off by default).
        let turnDetector: (any TurnDetector)? = try await {
            guard let path = args.string("smart-turn") else { return nil }
            return try await SmartTurnDetector(modelURL: URL(filePath: path),
                                               computeUnit: EngineFactory.computeUnit(args.string("turn-compute")) ?? .neuralEngine)
        }()
        PerfRecorder.shared.reset()
        let dir = try Output.directory(args, suite: "perf-dictation")
        var dump: [String] = []
        var hypotheses: [String] = []
        let speed = args.double("speed", default: 1)
        // Played audio per item: --lead-in S puts the speech onset S seconds after "Fn down" (trims/pads the
        // file's leading silence); --drop-start-ms N then drops the first N ms (a microphone that starts late).
        var played: [String: [Float]] = [:]
        // Word end times of the played audio from an offline pass (pseudo-alignment; GigaAM rnnt only).
        var alignment: [String: [StreamWord]] = [:]
        for item in items {
            var audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            if let leadIn = args.string("lead-in").flatMap(Double.init) { audio = WordTiming.withLeadIn(audio, seconds: leadIn) }
            let drop = Int(args.double("drop-start-ms", default: 0) * 16)
            if drop > 0 { audio = Array(audio.dropFirst(drop)) }
            played[item.id] = audio
            if let rnnt = engine as? GigaAMRNNTEngine { alignment[item.id] = try await rnnt.alignWords(audio) }
        }
        PerfRecorder.shared.reset()
        // --dev-probe (Debug builds): record the same per-stage developer timeline the app records, as
        // DevSessionRecord lines (dev_sessions.jsonl) — validates the in-app waterfall against the bench.
        let devProbe = args.flag("dev-probe")
        if devProbe { DevProbe.setEnabled(true) }
        var devRecords: [String] = []
        // Live insertion into a simulated field (--live-insert 0|1, --insert-target ax|pasteboard, …): stable words go
        // in while speaking; a shadow field gets today's segment-wise insertion, and the two must end up identical.
        let liveBench = try LiveInsertionBench(args)

        for round in 0..<(warmup + repeats) {
            if round == warmup { PerfRecorder.shared.reset() }
            for item in items {
                let audio = played[item.id] ?? []
                let silence = [Float](repeating: 0, count: Int(args.double("release-delay", default: 0) * 16))
                let source = FileAudioSource(samples: audio + silence, chunkMilliseconds: 10, speed: args.double("speed", default: 1))
                var options = DictationOptions()
                options.language = item.lang
                options.incremental = incremental
                options.speculativeTail = !args.flag("no-speculative")
                options.minPause = args.double("min-pause", default: options.minPause)
                options.normalizeVADInput = args.int("vad-normalize", default: 1) != 0
                options.turnDetection = turnDetector != nil
                options.turnThreshold = Float(args.double("turn-threshold", default: Double(options.turnThreshold)))
                options.turnCheckPause = args.double("turn-pause", default: options.turnCheckPause)
                options.incompletePause = args.double("incomplete-pause", default: options.minPause)
                // --turn-text 1: text cue from the speculative hypothesis (TurnTextRule), alone or fused with
                // --smart-turn; --turn-text-threshold 0.3 (P needed when the text says complete), --turn-hold-neutral 0|1
                options.turnTextCue = args.string("turn-text") == "1"
                options.turnTextThreshold = Float(args.double("turn-text-threshold", default: Double(options.turnTextThreshold)))
                if let v = args.string("turn-hold-neutral") { options.turnHoldOnNeutral = v != "0" }
                if let v = args.string("streaming-partials") { options.streamingPartials = v != "0" }
                options.partialHop = args.double("partial-hop", default: options.partialHop)
                options.partialInterval = args.double("partial-interval", default: options.partialInterval)
                let pipeline = DictationPipeline(engine: engine, source: source, vad: vad, turnDetector: turnDetector,
                                                 options: options)
                var trace = TraceContext(labels: ["item": item.id])
                trace.mark(.hotkeyDown)
                trace.mark(.hotkeyCallback)
                let probing = devProbe && round >= warmup
                if probing {
                    DevProbe.beginSession()
                    DevProbe.mark(.fnDown, at: trace.time(of: .hotkeyDown) ?? .now())
                }
                let events = try await pipeline.begin(trace: trace)
                let started = Timestamp.now()  // ≈ first sample played
                // Streaming insertion KPI: segment cut (pause detected) → final text ready to insert.
                let liveOptions = options
                let consumer = Task { @MainActor () -> (segments: [DictationSegment], display: WordTiming.Display,
                                                         summary: InsertionSession.Summary, field: SimulatedField,
                                                         shadow: String) in
                    // The app's insertion (`InsertionSession`) into a simulated field; this side only measures.
                    let log = BenchInsertionLog(started: started, shadow: liveBench.fieldPrefix,
                                                replacements: liveBench.replacements)
                    let field = SimulatedField(text: liveBench.fieldPrefix, target: liveBench.target)
                    let recipe = DictationTextRecipe(fillers: { liveOptions.postProcess($0) },
                                                     fillerPhrases: liveOptions.removedFillerPhrases,
                                                     replacements: liveBench.replacements)
                    let session = InsertionSession(field: field, presenter: nil, recipe: recipe,
                                                   live: .fixed(liveBench.policy), progress: { log.record($0) })
                    let summary = await session.run(events)
                    return (log.segments, log.display, summary, field, log.shadow)
                }
                // Wait until the file has been fully replayed, then "release" the key.
                // Users release the key some time after they stop talking: --release-delay (ms, default 0)
                // keeps feeding silence after the clip before the release.
                let releaseDelay = args.double("release-delay", default: 0) / 1000
                let duration = AudioFormat.duration(ofSamples: audio.count) / speed
                try await Task.sleep(for: .seconds(duration + releaseDelay))
                var release = TraceContext()
                release.mark(.hotkeyUp)
                if probing { DevProbe.mark(.fnUp, at: release.time(of: .hotkeyUp) ?? .now()) }
                let result = try await pipeline.end(trace: release)
                let (segments, display, summary, field, shadow) = await consumer.value
                let timeline = summary.timeline
                let fieldText = await field.text
                PerfRecorder.shared.record("dictation.insert_calls_per_item", Double(await field.calls))
                PerfRecorder.shared.record("dictation.live_chunks_per_item", Double(summary.chunks))
                PerfRecorder.shared.record("dictation.live_divergences_per_item", Double(summary.divergences))
                PerfRecorder.shared.record("dictation.live_identical", fieldText == shadow ? 1 : 0)
                if fieldText != shadow, args.flag("verbose") { print("[\(item.id)] DIVERGED\n  live:   \(fieldText)\n  shadow: \(shadow)") }
                let devLog = probing ? DevProbe.endSession() : nil
                PerfRecorder.shared.record("dictation.segments_per_item", Double(result.segments))
                display.record(alignment: alignment[item.id] ?? [], speed: speed,
                               audioSeconds: AudioFormat.duration(ofSamples: audio.count))
                if let ref = item.refText {
                    PerfRecorder.shared.record("dictation.first_word_ok",
                                               WordTiming.firstWord(result.text) == WordTiming.firstWord(ref) ? 1 : 0)
                }
                if round == warmup + repeats - 1 {
                    let record: [String: Any] = [
                        "id": item.id, "text": result.text, "raw_text": result.rawText, "ref": item.refText,
                        "ref_punct": item.refPunctText ?? "", "samples": audio.count,
                        "segments": segments.map { ["index": $0.index, "text": $0.text, "start": $0.range.lowerBound,
                                                    "end": $0.range.upperBound, "at_release": $0.atRelease,
                                                    "turn": $0.turnCommit] },
                        "turn_checks": await pipeline.turnChecks.map { check -> [String: Any] in
                            var row: [String: Any] = ["sample": check.sample, "segment_start": check.segmentStart,
                                                      "segment": check.segment, "text": check.text,
                                                      "commit": check.decision.commit, "hold": check.decision.hold]
                            if let p = check.probability { row["p"] = Double(p) }
                            if let cue = check.cue { row["cue"] = cue.rawValue }
                            if let pause = check.pause { row["pause"] = pause }
                            return row
                        },
                    ]
                    let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .withoutEscapingSlashes])
                    dump.append(String(decoding: data, as: UTF8.self))
                    let hypothesis = HypothesisRecord(id: item.id, engine: engine.descriptor.variantKey, lang: item.lang,
                                                      domain: item.domain, hyp: result.text, ref: item.refText,
                                                      refPunct: item.refPunctText,
                                                      audioSeconds: AudioFormat.duration(ofSamples: audio.count), computeMs: 0)
                    hypotheses.append(try hypothesis.jsonLine())
                }
                var finished = result.trace
                finished.mark(.inserted)
                PerfRecorder.shared.record(finished)
                if let log = devLog {  // after the trace is recorded: alignment must not count as insertion time
                    var words: (visible: [Double], inserted: [Double]) = ([], [])
                    if let rnnt = engine as? GigaAMRNNTEngine, let origin = log.audioOrigin {
                        let recorded = await pipeline.recordedAudio()
                        var alignment: [(word: String, end: Double)] = []
                        for cut in log.all(.segmentCut) {
                            let range = Int(cut.value)..<min(Int(cut.value2), recorded.count)
                            guard !range.isEmpty else { continue }
                            let aligned = (try? await rnnt.alignWords(Array(recorded[range]), offsetSamples: range.lowerBound)) ?? []
                            alignment += aligned.map { ($0.text, $0.end) }
                        }
                        words = timeline.latencies(alignment: alignment, origin: origin)
                    }
                    var record = DictationWaterfall.build(log, words: words, labels: ["item": item.id, "source": "bench"])
                    record.metrics["partial_updates"] = Double(timeline.partialUpdates)
                    record.metrics["partial_rewrites"] = Double(timeline.rewrites)
                    if let line = try? DevSessionRecord.encoder().encode(record) { devRecords.append(String(decoding: line, as: UTF8.self)) }
                }
                if round == warmup + repeats - 1, args.flag("verbose") { print("[\(item.id)] \(result.text)") }
            }
        }
        try dump.joined(separator: "\n").write(to: dir.appending(path: "segments.jsonl"), atomically: true, encoding: .utf8)
        if devProbe {
            try devRecords.joined(separator: "\n").write(to: dir.appending(path: "dev_sessions.jsonl"), atomically: true, encoding: .utf8)
            print("dev probe: \(devRecords.count) sessions → \(dir.appending(path: "dev_sessions.jsonl").path)")
        }
        try Output.finish(dir, suite: "perf-dictation", args,
                          labels: ["engine": engine.descriptor.variantKey, "incremental": String(incremental),
                                   "speculative": String(!args.flag("no-speculative")),
                                   "vad": args.string("vad", default: "energy"),
                                   "release_delay_ms": args.string("release-delay", default: "0"),
                                   "smart_turn": args.string("smart-turn") == nil ? "off" :
                                       "t=\(args.string("turn-threshold", default: "0.7")) text=\(args.string("turn-text", default: "0"))/\(args.string("turn-text-threshold", default: "0.3")) check=\(args.string("turn-pause", default: "0.2")) incomplete=\(args.string("incomplete-pause", default: "min"))",
                                   "manifest": manifestURL.lastPathComponent,
                                   "turn_text": args.string("turn-text", default: "0"),
                                   "streaming_partials": args.string("streaming-partials", default: "1"),
                                   "partial_hop": args.string("partial-hop", default: "0.32"),
                                   "lead_in": args.string("lead-in", default: "file"),
                                   "drop_start_ms": args.string("drop-start-ms", default: "0"),
                                   "vad_normalize": args.string("vad-normalize", default: "1")]
                              .merging(liveBench.labels) { a, _ in a },
                          hypotheses: hypotheses)
    }
}

/// Cold (first specialization) vs warm (cache hit) model load times.
enum ModelLoadSuite {
    static func run(_ args: Arguments) async throws {
        let repeats = args.int("repeat", default: 10)
        PerfRecorder.shared.reset()
        for _ in 0..<repeats {
            let engine = try EngineFactory.make(args)
            try await engine.prepare()
        }
        try Output.finish(try Output.directory(args, suite: "model-load"), suite: "model-load", args)
    }
}

/// One model load as the app does it (`CoreMLRunner`): compile and load time per function, the runner with the app's
/// CPU bridge and its handover, Core ML's program cache size (`RunnerLoadCoreML.swift`).
enum RunnerLoadSuite {
    static func run(_ args: Arguments) async throws {
        let url = URL(filePath: try args.require("model"))
        let only = args.string("only").map { Set($0.split(separator: ",").map(String.init)) }
        try await coreML(url: url, unit: EngineFactory.computeUnit(args.string("compute")), only: only, args: args)
    }
}

/// Deterministic noise generator (`WordTiming`).
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func unit() -> Double { Double(next() >> 11) / Double(1 << 53) }
}
