import CoreAI
import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaPipelines
import SorokaCalls
import SorokaReference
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
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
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
            lines.append(String(decoding: try encoder.encode(record), as: UTF8.self))
            if args.flag("verbose") || index < 3 { print("[\(item.id)] \(record.hyp)") }
        }
        try lines.joined(separator: "\n").write(to: dir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        let report = PerfReport(suite: "asr", environment: Output.environment(args),
                                labels: ["engine": engine.descriptor.variantKey, "manifest": manifestURL.lastPathComponent,
                                         "size_bytes": String(engine.descriptor.sizeBytes)],
                                metrics: PerfRecorder.shared.snapshot())
        try report.write(to: dir.appending(path: "perf.json"))
        print("\(items.count) items → \(dir.path)")
        Output.printSummary(report.metrics)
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
        // --vad energy|<path to Silero explicit-state .aimodel> (default: energy)
        let vad: any VoiceActivityDetector = try await {
            if let path = args.string("vad"), path != "energy" { return try await SileroVAD(modelURL: URL(filePath: path)) }
            return EnergyVAD()
        }()
        // --smart-turn <smart_turn_v3_2_fp16.aimodel> [--turn-compute ane|cpu] [--turn-threshold 0.7]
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
                let verbose = args.flag("verbose")
                let consumer = Task { () -> (segments: [DictationSegment], display: WordTiming.Display, timeline: DictationWordTimeline,
                                             live: LiveInsertionCursor, field: SimulatedField, shadow: String) in
                    var segments: [DictationSegment] = []
                    var display = WordTiming.Display()
                    var timeline = DictationWordTimeline()
                    let replacements = liveBench.replacements
                    var live = LiveInsertionCursor(policy: liveBench.policy, fillers: { liveOptions.postProcess($0) },
                                                   replacements: { replacements.apply($0) },
                                                   replacementKeys: replacements.entries.map(\.from),
                                                   fillerPhrases: liveOptions.removedFillerPhrases)
                    var field = SimulatedField(text: liveBench.fieldPrefix, target: liveBench.target)
                    var shadow = liveBench.fieldPrefix
                    func ms(_ t: Timestamp) -> Double { started.milliseconds(to: t) }
                    /// A live chunk of segment `index` into the field.
                    func insertChunk(_ chunk: String, segment index: Int) async {
                        if probing { DevProbe.mark(.chunkInsertStart, a: index) }
                        let (landed, method) = await field.insert(chunk)
                        let words = WordTiming.words(live.inserted).count
                        display.chunkInserted(segment: index, words: words, at: ms(landed))
                        if probing {
                            DevProbe.mark(.chunkInsertEnd, at: landed, a: index, b: method, c: words)
                            timeline.inserted(segment: index, words: words, at: landed)
                        }
                    }
                    func perform(_ steps: [LiveInsertionStep], segment index: Int) async -> Timestamp? {
                        var landed: Timestamp?
                        for step in steps {
                            switch step {
                            case .insert(let text):
                                landed = await field.insert(text).landed
                            case let .correct(inserted, final, fallback):
                                let fixed = await field.replaceBeforeCaret(inserted, with: final)
                                if verbose { print("  divergence #\(index): «\(inserted)» → «\(final)»") }
                                if !fixed, !fallback.isEmpty { _ = await field.insert(fallback) }
                                landed = .now()
                                PerfRecorder.shared.record("dictation.live_corrected", fixed ? 1 : 0)
                                if probing { DevProbe.mark(.liveDivergence, a: index, b: fixed ? 1 : 0) }
                            }
                        }
                        return landed
                    }
                    for await event in events {
                        let now = Timestamp.now()
                        display.apply(event, at: started.milliseconds(to: now))
                        if probing {
                            // As the app's overlay hook: partial shown.
                            if case .partial(let partial) = event, !partial.isEmpty {
                                DevProbe.mark(.partialShown, at: now, a: partial.stable.split(whereSeparator: \.isWhitespace).count,
                                              b: partial.volatile.split(whereSeparator: \.isWhitespace).count, c: partial.text.count)
                            }
                            timeline.apply(event, at: now)
                        }
                        if case .partial(let partial) = event,
                           let chunk = live.partial(segment: partial.segment, words: partial.words, agreed: partial.agreed,
                                                    evidence: partial.evidence, now: ms(now) / 1000, preceding: { field.preceding }) {
                            await insertChunk(chunk, segment: partial.segment)
                        }
                        if case .segment(let segment) = event {
                            // Today's behaviour, for the identity check.
                            shadow += InsertionFormatter.format(replacements.apply(segment.text), precedingText: String(shadow.suffix(64)))
                            if probing { DevProbe.mark(.insertStart, a: segment.index) }
                            let steps = live.final(segment: segment.index, text: segment.text, preceding: { field.preceding })
                            let landed = await perform(steps, segment: segment.index) ?? .now()
                            display.landed(segment: segment.index, at: ms(landed))
                            if probing {
                                DevProbe.mark(.insertEnd, at: landed, a: segment.index, b: steps.isEmpty ? 3 : field.target == .ax ? 0 : 1)
                                timeline.inserted(segment: segment.index, at: landed)
                            }
                            if let chunk = live.resume(now: ms(.now()) / 1000, preceding: { field.preceding }) {
                                await insertChunk(chunk, segment: live.segment)
                            }
                        }
                        if case .segment(let segment) = event {
                            PerfRecorder.shared.record("dictation.segment_ready_ms", segment.cutAt.milliseconds(to: now))
                            // Commit latency while the key is held: end of speech → final segment text ready.
                            if !segment.atRelease {
                                PerfRecorder.shared.record("dictation.speech_end_to_segment_ms",
                                                           segment.speechEndedAt.milliseconds(to: now))
                            }
                            segments.append(segment)
                        }
                    }
                    _ = await perform(live.finish(), segment: live.segment)
                    return (segments, display, timeline, live, field, shadow)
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
                let (segments, display, timeline, live, field, shadow) = await consumer.value
                PerfRecorder.shared.record("dictation.insert_calls_per_item", Double(field.calls))
                PerfRecorder.shared.record("dictation.live_chunks_per_item", Double(live.chunks))
                PerfRecorder.shared.record("dictation.live_divergences_per_item", Double(live.divergences))
                PerfRecorder.shared.record("dictation.live_identical", field.text == shadow ? 1 : 0)
                if field.text != shadow, args.flag("verbose") { print("[\(item.id)] DIVERGED\n  live:   \(field.text)\n  shadow: \(shadow)") }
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
                    let encoder = JSONEncoder()
                    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
                    hypotheses.append(String(decoding: try encoder.encode(hypothesis), as: UTF8.self))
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
        try hypotheses.joined(separator: "\n").write(to: dir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        let report = PerfReport(suite: "perf-dictation", environment: Output.environment(args),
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
                                         "drop_start_ms": args.string("drop-start-ms", default: "0")]
                                    .merging(liveBench.labels) { a, _ in a },
                                metrics: PerfRecorder.shared.snapshot())
        try report.write(to: dir.appending(path: "perf.json"))
        Output.printSummary(report.metrics)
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
        let dir = try Output.directory(args, suite: "model-load")
        let report = PerfReport(suite: "model-load", environment: Output.environment(args),
                                metrics: PerfRecorder.shared.snapshot())
        try report.write(to: dir.appending(path: "perf.json"))
        Output.printSummary(report.metrics)
    }
}

/// One `CoreAIRunner` load as the app does it: where the model came from (AOT `.aimodelc`, cache, JIT) and how long.
/// `--prewarm 1` starts `CoreAIRunner.prewarm` first and then creates the runner (it must wait, not specialize twice).
enum RunnerLoadSuite {
    static func run(_ args: Arguments) async throws {
        let url = URL(filePath: try args.require("model"))
        let unit = EngineFactory.computeUnit(args.string("compute"))
        let only = args.string("only").map { Set($0.split(separator: ",").map(String.init)) }
        if url.pathExtension == "mlmodelc" { return try await coreML(url: url, unit: unit, only: only, args: args) }
        guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
        print("device architecture:", AIModel.deviceArchitectureName, "· process:", ProcessInfo.processInfo.processName)
        print("aimodelc:", AOTModel.compiledURL(for: url, options: unit.map { SpecializationOptions(preferredComputeUnitKind: $0.coreAI) } ?? .default)?.lastPathComponent ?? "none")
        let start = Timestamp.now()
        var prewarm: Task<Void, Never>?
        if args.int("prewarm", default: 0) == 1 {
            prewarm = CoreAIRunner.prewarm([ModelPrewarmRequest(url: url, computeUnit: unit, only: only)])
            try await Task.sleep(for: .milliseconds(20))
        }
        let bridge = args.string("cpu-bridge").flatMap(Int.init).map { Duration.milliseconds($0) }
        let runner = try await CoreAIRunner(url: url, computeUnit: unit?.coreAI, only: only, cpuBridgeAfter: bridge)
        print(String(format: "runner: %@ in %.1f ms (since start %.1f ms), functions %@, on CPU bridge: %@",
                     runner.loadSource.rawValue, runner.loadMilliseconds, start.milliseconds(to: .now()),
                     runner.functionNames.joined(separator: ","), await runner.isBridgedOnCPU ? "yes" : "no"))
        let shapes = runner.inputNames.compactMap { name in runner.inputShape(name).map { (name, $0) } }
        if shapes.count == runner.inputNames.count, shapes.allSatisfy({ $0.1.allSatisfy { $0 > 0 } }) {
            // Same input through the bridge and (after the handover) the ANE. Scalar inputs (lengths) get the
            // last dimension of the first tensor input.
            let full = shapes.first { $0.1.reduce(1, *) > 1 }?.1.last ?? 1
            var input: [String: (values: [Float], shape: [Int])] = [:]
            for (name, shape) in shapes {
                let n = shape.reduce(1, *)
                input[name] = (n == 1 ? [Float(full)] : (0..<n).map { Float(sin(Double($0) * 0.01)) }, shape)
            }
            // Debug: real input from files (`--features <raw f16 file, the first input's shape> --length <n>`),
            // first output dumped as raw f32 (`--dump <file>`) — to compare with the Python converter's run.
            if let path = args.string("features"), let first = shapes.first {
                let data = try Data(contentsOf: URL(filePath: path))
                let halves = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                input[first.0] = (halves.map(Float.init), first.1)
                if let n = args.string("length").flatMap(Double.init), let scalar = shapes.first(where: { $0.1.reduce(1, *) == 1 }) {
                    input[scalar.0] = ([Float(n)], scalar.1)
                }
            }
            let first = try await runner.run(inputs: input, output: runner.outputNames[0])
            if let dump = args.string("dump") {
                try first.values.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(filePath: dump))
            }
            while await runner.isBridgedOnCPU { try await Task.sleep(for: .milliseconds(100)) }
            print(String(format: "on ANE after %.1f ms", start.milliseconds(to: .now())))
            let second = try await runner.run(inputs: input, output: runner.outputNames[0])
            let diff = zip(first.values, second.values).map { abs($0 - $1) }.max() ?? 0
            print("max |output before − after handover| =", diff, "of max", second.values.map(abs).max() ?? 0)
        }
        await prewarm?.value
    }
}

/// Live-caption quality/compute: stream each file through Parakeet Unified's buffered streaming encoder
/// (as fast as possible, 160 ms feeds) and score the streamed transcript; `live.hop_ms` is compute per hop
/// (must stay below the hop duration; user-visible latency ≈ lookahead + hop compute).
///   soroka-bench asr-stream --model …/parakeet_unified_en_ane_pal6.aimodel --latency 560ms --manifest … --out dir
///                           [--hop 0.16] [--volatile 1|0]   # simulated real time: live.first_seen_ms / live.committed_ms
///                           # (word end → first shown / committed), live.flicker_per_min; --volatile 0: no lookahead tail
enum StreamSuite {
    static func run(_ args: Arguments) async throws {
        if args.string("engine") == "gigaam-rnnt" { return try await GigaAMStreamSuite.run(args) }
        let manifestURL = try ManifestItem.resolve(args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        let model = URL(filePath: try args.require("model"))
        let engine = try ParakeetEngine(modelURL: model, quantization: EngineFactory.quantization(from: model.lastPathComponent),
                                        encoderUnit: EngineFactory.computeUnit(args.string("compute")) ?? .neuralEngine)
        engine.cpuBridgeAfter = args.string("cpu-bridge").flatMap(Int.init).map { .milliseconds($0) }
        guard let latency = ParakeetEngine.StreamingLatency(rawValue: args.string("latency", default: "560ms")) else {
            throw BenchError.missingArgument("latency (160ms|560ms|1120ms)")
        }
        try await engine.prepareStreaming(latency)
        PerfRecorder.shared.reset()
        let variant = "\(engine.descriptor.variantKey)@stream\(latency.rawValue)"
        let dir = try Output.directory(args, suite: "asr")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var lines: [String] = []
        let volatileTail = args.int("volatile", default: 1) == 1
        let feedSamples = Int(args.double("hop", default: 0.16) * 16_000)
        var rewritten = 0, audioSeconds = 0.0
        for (index, item) in items.enumerated() {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            let stream = try await engine.makeStream(latency)
            stream.volatileTail = volatileTail
            let start = Timestamp.now()
            // Simulated real time (like the GigaAM stream suite): audio arrives in `--hop` feeds; virtual clock =
            // audio time + compute. Per committed word: word end → first shown at its position / committed.
            var clock = 0.0
            var committed: [StreamWord] = []
            var shown: [String] = []
            var commitTime: [Double] = []
            var firstSeen: [Double] = []
            func display(_ update: StreamUpdate, at time: Double) {
                let before = committed.count
                committed += update.committed
                commitTime += Array(repeating: time, count: update.committed.count)
                let now = committed.map(\.text) + update.volatile.map(\.text)
                for i in shown.indices where i >= before && (i >= now.count || now[i] != shown[i]) { rewritten += 1 }
                while firstSeen.count < now.count { firstSeen.append(time) }
                shown = now
            }
            var position = 0
            while position < audio.count {
                let end = min(position + feedSamples, audio.count)
                let t0 = Timestamp.now()
                let update = try await stream.push(Array(audio[position..<end]))
                clock = max(clock, Double(end) / 16_000) + t0.milliseconds(to: .now()) / 1000
                display(update, at: clock)
                position = end
            }
            let t0 = Timestamp.now()
            let last = try await stream.finishWords()
            clock = max(clock, Double(audio.count) / 16_000) + t0.milliseconds(to: .now()) / 1000
            display(last, at: clock)
            let ms = start.milliseconds(to: .now())
            for (i, word) in committed.enumerated() where commitTime[i] < clock {  // mid-stream commits only
                PerfRecorder.shared.record("live.committed_ms", max(0, commitTime[i] - word.end) * 1000)
                if i < firstSeen.count { PerfRecorder.shared.record("live.first_seen_ms", max(0, firstSeen[i] - word.end) * 1000) }
            }
            audioSeconds += Double(audio.count) / 16_000
            let text = stream.text.trimmingCharacters(in: .whitespaces)
            let record = HypothesisRecord(id: item.id, engine: variant, lang: item.lang, domain: item.domain, hyp: text,
                                          ref: item.refText, refPunct: item.refPunctText,
                                          audioSeconds: AudioFormat.duration(ofSamples: audio.count), computeMs: ms)
            lines.append(String(decoding: try encoder.encode(record), as: UTF8.self))
            if args.flag("verbose") || index < 3 { print("[\(item.id)] \(text)") }
        }
        PerfRecorder.shared.record("live.flicker_per_min", Double(rewritten) / max(audioSeconds / 60, 1e-9))
        try lines.joined(separator: "\n").write(to: dir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        let report = PerfReport(suite: "asr-stream", environment: Output.environment(args),
                                labels: ["engine": variant, "manifest": manifestURL.lastPathComponent,
                                         "size_bytes": String(engine.descriptor.sizeBytes)],
                                metrics: PerfRecorder.shared.snapshot())
        try report.write(to: dir.appending(path: "perf.json"))
        print("\(items.count) items → \(dir.path)")
        Output.printSummary(report.metrics)
    }
}

/// GigaAM rnnt buffered streaming (`GigaAMRNNTEngine.Stream`), simulated real time: audio arrives in `--hop` chunks;
/// a hop starts when its audio has arrived and the previous hop is done (virtual clock = audio time + compute).
/// Per word (final transcript): latency audio (word end) → first shown correctly at its position (`live.partial_ms`)
/// (`live.first_seen_ms`: any word first shown at its position) and → committed (`live.committed_ms`); `live.flicker_per_min` = displayed words later rewritten, per audio minute.
///   soroka-bench asr-stream --engine gigaam-rnnt --model …/e2e_rnnt_pal6 --step-dir …/e2e_rnnt_fused --hop 0.32
///                           [--vad <silero .aimodel>] [--max-window 9.9] [--min-pause 0.4] --manifest … --out dir
enum GigaAMStreamSuite {
    static func run(_ args: Arguments) async throws {
        let manifestURL = try ManifestItem.resolve(args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        guard let engine = try EngineFactory.make(args) as? GigaAMRNNTEngine else { throw BenchError.unknownEngine("gigaam-rnnt") }
        try await engine.prepare()
        let hop = args.double("hop", default: 0.32)
        let vad: any VoiceActivityDetector = try await {
            if let path = args.string("vad"), path != "energy" { return try await SileroVAD(modelURL: URL(filePath: path)) }
            return EnergyVAD()
        }()
        PerfRecorder.shared.reset()
        let variant = "\(engine.descriptor.variantKey)@stream\(Int(hop * 1000))ms"
        let dir = try Output.directory(args, suite: "asr")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var lines: [String] = []
        var rewritten = 0, audioSeconds = 0.0
        let hopSamples = Int(hop * 16_000)
        for (index, item) in items.enumerated() {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            await vad.reset()
            let stream = engine.makeStream(hop: hop, vad: vad)
            stream.maxWindow = args.double("max-window", default: stream.maxWindow)
            stream.minPause = args.double("min-pause", default: stream.minPause)
            stream.leftContext = args.double("left-context", default: stream.leftContext)
            stream.rightContext = args.double("right-context", default: stream.rightContext)
            let start = Timestamp.now()
            var clock = 0.0  // virtual seconds since the call started
            var shown: [String] = []  // committed + volatile as displayed
            var committedCount = 0
            var firstCorrect: [Int: (text: String, time: Double)] = [:]  // index → first time shown with that text
            var commitTime: [Double] = []
            var firstSeen: [Double] = []  // index → first time any word was shown there
            func display(_ update: StreamUpdate, at time: Double) {
                committedCount += update.committed.count
                commitTime += Array(repeating: time, count: update.committed.count)
                let now = stream.committed.map(\.text) + update.volatile.map(\.text)
                for i in shown.indices where i >= committedCount - update.committed.count && (i >= now.count || now[i] != shown[i]) {
                    rewritten += 1
                }
                for (i, w) in now.enumerated() where firstCorrect[i]?.text != w { firstCorrect[i] = (w, time) }
                while firstSeen.count < now.count { firstSeen.append(time) }
                shown = now
            }
            var position = 0
            while position < audio.count {
                let end = min(position + hopSamples, audio.count)
                let t0 = Timestamp.now()
                let update = try await stream.push(Array(audio[position..<end]))
                let compute = t0.milliseconds(to: .now()) / 1000
                clock = max(clock, Double(end) / 16_000) + compute
                PerfRecorder.shared.record("live.push_ms", compute * 1000)
                display(update, at: clock)
                position = end
            }
            let t0 = Timestamp.now()
            let last = try await stream.finish()
            clock = max(clock, Double(audio.count) / 16_000) + t0.milliseconds(to: .now()) / 1000
            display(last, at: clock)
            let ms = start.milliseconds(to: .now())
            for (i, word) in stream.committed.enumerated() {
                // Words committed by `finish` (end of file) have no live deadline: report only mid-stream commits.
                guard i < commitTime.count, commitTime[i] < clock else { continue }
                PerfRecorder.shared.record("live.committed_ms", max(0, commitTime[i] - word.end) * 1000)
                if i < firstSeen.count { PerfRecorder.shared.record("live.first_seen_ms", max(0, firstSeen[i] - word.end) * 1000) }
                if let seen = firstCorrect[i], seen.text == word.text {
                    PerfRecorder.shared.record("live.partial_ms", max(0, min(seen.time, commitTime[i]) - word.end) * 1000)
                }
            }
            audioSeconds += Double(audio.count) / 16_000
            let text = stream.text
            let record = HypothesisRecord(id: item.id, engine: variant, lang: item.lang, domain: item.domain, hyp: text,
                                          ref: item.refText, refPunct: item.refPunctText,
                                          audioSeconds: AudioFormat.duration(ofSamples: audio.count), computeMs: ms)
            lines.append(String(decoding: try encoder.encode(record), as: UTF8.self))
            if args.flag("verbose") || index < 3 { print("[\(item.id)] \(text)") }
        }
        PerfRecorder.shared.record("live.flicker_per_min", Double(rewritten) / max(audioSeconds / 60, 1e-9))
        try lines.joined(separator: "\n").write(to: dir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        let report = PerfReport(suite: "asr-stream", environment: Output.environment(args),
                                labels: ["engine": variant, "manifest": manifestURL.lastPathComponent,
                                         "size_bytes": String(engine.descriptor.sizeBytes)],
                                metrics: PerfRecorder.shared.snapshot())
        try report.write(to: dir.appending(path: "perf.json"))
        print("\(items.count) items → \(dir.path)")
        Output.printSummary(report.metrics)
    }
}

/// Prints audio processes and which of them CallDetector considers an active call (no permissions needed).
enum CallsSuite {
    // periphery:ignore:parameters args - same signature as every suite
    static func run(_ args: Arguments) {
        let calls = CallDetector.activeCalls()
        print(calls.isEmpty ? "no active calls" : calls.map { "\($0.bundleID) pid=\($0.pid)" }.joined(separator: "\n"))
    }
}

/// Watches for calls the way the app does and prints each change with its latency:
///   soroka-bench call-watch [--mode events|poll] [--seconds 600]
/// `events`: `CallMonitor` (Core Audio listeners, the app since 2026-10-07); `poll`: the old 3 s scan, for comparing
/// idle wake-ups (`top -l 2 -s 60 -stats pid,command,idlew -pid <pid>`).
enum CallWatchSuite {
    static func run(_ args: Arguments) async throws {
        let seconds = args.double("seconds", default: 600)
        let started = Timestamp.now()
        let stamp: @Sendable () -> String = { String(format: "%7.1f s", started.milliseconds(to: .now()) / 1_000) }
        let describe: @Sendable (CallDetector.ActiveCall?) -> String = { call in
            call.map { "\($0.bundleID) pid=\($0.pid)" } ?? "no call"
        }
        print("pid \(getpid()), watching for \(Int(seconds)) s")
        if args.string("mode", default: "events") == "poll" {
            var last: CallDetector.ActiveCall??
            var scans = 0
            while started.milliseconds(to: .now()) < seconds * 1_000 {
                let call = CallDetector.activeCalls().first
                scans += 1
                if last != .some(call) { print("\(stamp())  \(describe(call))  (poll: up to 3 s late)") }
                last = .some(call)
                try await Task.sleep(for: .seconds(3))
            }
            print("\(scans) scans")
        } else {
            let monitor = CallMonitor()
            monitor.start { call in print("\(stamp())  \(describe(call))") }
            try await Task.sleep(for: .seconds(seconds))
            monitor.stop()
            print("\(monitor.scans) scans")
            if let detect = PerfRecorder.shared.snapshot()["calls.detect_ms"] {
                print(String(format: "event → detected: n=%d p50 %.0f ms, max %.0f ms", detect.count, detect.p50, detect.max))
            }
        }
    }
}

/// Simulated call: two files as the mic ("Я") and app ("Собеседники") channels, transcribed by role,
/// stored (LZFSE JSON) and exported as Markdown.
///   soroka-bench call-sim --mic a.wav --system b.wav --engine gigaam --model … [--vad <silero>] [--speed 100]
enum CallSimSuite {
    static func run(_ args: Arguments) async throws {
        let engine = try EngineFactory.make(args)
        try await engine.prepare()
        func vad() async throws -> any VoiceActivityDetector {
            if let path = args.string("vad"), path != "energy" { return try await SileroVAD(modelURL: URL(filePath: path)) }
            return EnergyVAD()
        }
        let speed = args.double("speed", default: 100)
        let mic = try FileAudioSource(url: URL(filePath: try args.require("mic")), speed: speed)
        let system = try FileAudioSource(url: URL(filePath: try args.require("system")), speed: speed)
        let me = CallTranscriber(speaker: .me, engine: engine, vad: try await vad(), language: .ru)
        let others = CallTranscriber(speaker: .others, engine: engine, vad: try await vad(), language: .ru)
        let start = Timestamp.now()
        async let a = me.run(try await mic.startCapture())
        async let b = others.run(try await system.startCapture())
        let segments = try await a + b
        let duration = Double(max(mic.samples.count, system.samples.count)) / 16_000
        var transcript = CallTranscript(startedAt: Date(), duration: duration, app: "simulation", language: .ru,
                                        engine: engine.descriptor.variantKey, segments: segments)
        if let dir = args.string("diarize") {
            // Final pass: diarize the app channel, then recognize per speaker turn (mic stays "Я").
            guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
            let diarizer = try await PyannoteDiarizer(directory: URL(filePath: dir))
            let turns = try await diarizer.diarize(CallFinalPass.diarizationInput(system.samples))
            let remote = try await CallFinalPass.transcribeByTurns(system.samples, turns: turns, engine: engine, language: .ru)
            transcript = CallTranscript(id: transcript.id, startedAt: transcript.startedAt, duration: duration,
                                        app: transcript.app, language: .ru, engine: transcript.engine,
                                        segments: transcript.segments.filter { $0.speaker == .me } + remote)
        }
        let store = CallStore(directory: URL(filePath: args.string("out", default: "Bench/results") + "/calls"))
        let url = try store.save(transcript)
        let reloaded = try store.load(transcript.id)
        print(try TranscriptExport.render(reloaded, as: .markdown))
        let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        print(String(format: "processed in %.0f ms; stored %d bytes (%.1f KB per hour of call) → %@",
                     start.milliseconds(to: .now()), size, Double(size) / max(duration, 1) * 3600 / 1024, url.path))
    }
}

/// Offline diarization → RTTM (compare with the Python reference via pyannote.metrics).
///   soroka-bench diarize --dir Tools/convert/diarization/out/pyannote --audio x.wav --rttm out.rttm
///   soroka-bench diarize --engine nemotron --dir Tools/convert/nemotron_diar/out/coreai \
///       [--file nemotron_diar_low_fp16.aimodel] [--compute ane|cpu] [--bridge 0.5] \
///       --manifest Bench/manifests/diar_ami.jsonl --out <run dir> [--dump-probs true]
/// Manifest mode writes <id>.rttm + <id>.json (audio_s, latency, ms_per_audio_s, speakers — the format of
/// Bench/scripts/score_live_diar.py) per item; `--dump-probs` also writes the 10 ms probabilities <id>.f32 [T, 8].
enum DiarizeSuite {
    struct Item: Decodable { var id: String; var audio: String }

    enum Diarizer {
        /// pyannote / LS-EEND (SorokaReference, Core AI only): turns of a whole recording + label latency.
        case reference(@Sendable ([Float]) async throws -> [SpeakerTurn], latency: Double)
        case nemotron(NemotronDiarizer, bridge: Double)
    }

    static func make(_ args: Arguments) async throws -> Diarizer {
        let dir = URL(filePath: try args.require("dir"))
        switch args.string("engine") {
        case "ls-eend":
            guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
            let model = try await LSEENDDiarizer(directory: dir, file: args.string("file", default: "ls_eend_dih3_step_fp16.aimodel"))
            return .reference({ try await model.diarize($0) }, latency: 0.95)
        case "nemotron":
            let unit = EngineFactory.computeUnit(args.string("compute")) ?? .neuralEngine
            let model = try await NemotronDiarizer(directory: dir, file: args.string("file", default: "nemotron_diar_low_fp16.aimodel"),
                                                   computeUnit: unit)
            return .nemotron(model, bridge: args.double("bridge", default: 0))
        default:
            guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
            let model = try await PyannoteDiarizer(directory: dir)
            return .reference({ try await model.diarize($0) }, latency: 0)
        }
    }

    /// Turns + (Nemotron only) 10 ms probabilities and the per-step latency.
    static func diarize(_ d: Diarizer, _ audio: [Float]) async throws -> (turns: [SpeakerTurn], probs: [[Float]]?, latency: Double) {
        switch d {
        case .reference(let diarize, let latency): return (try await diarize(audio), nil, latency)
        case .nemotron(let m, let bridge):
            let stream = try m.makeStream()
            _ = try await stream.feed(audio)
            _ = try await stream.finish()
            return (NemotronDiarizer.turns(stream.activity, bridge: bridge), stream.activity, m.config.latencySeconds)
        }
    }

    static func rttm(_ turns: [SpeakerTurn], uri: String) -> String {
        turns.map { String(format: "SPEAKER %@ 1 %.3f %.3f <NA> <NA> SPEAKER_%02d <NA> <NA>\n", uri, $0.start, $0.end - $0.start, $0.speaker) }
            .joined()
    }

    static func run(_ args: Arguments) async throws {
        let diarizer = try await make(args)
        if let manifest = args.string("manifest") {
            try await runManifest(args, diarizer: diarizer, manifest: URL(filePath: manifest))
            return
        }
        let audioURL = URL(filePath: try args.require("audio"))
        let audio = try AudioFileLoader.load(audioURL)
        let start = Timestamp.now()
        let turns = try await diarize(diarizer, audio).turns
        let ms = start.milliseconds(to: .now())
        let uri = audioURL.deletingPathExtension().lastPathComponent
        try rttm(turns, uri: uri).write(to: URL(filePath: try args.require("rttm")), atomically: true, encoding: .utf8)
        let seconds = Double(audio.count) / 16_000
        print(String(format: "%d turns, %d speakers, %.1f s audio in %.0f ms (RTFx %.1f)", turns.count,
                     Set(turns.map(\.speaker)).count, seconds, ms, seconds * 1000 / ms))
        Output.printSummary(PerfRecorder.shared.snapshot().filter { $0.key.hasPrefix("diarization.") })
    }

    static func runManifest(_ args: Arguments, diarizer: Diarizer, manifest: URL) async throws {
        let out = URL(filePath: try args.require("out"))
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let items = try String(contentsOf: manifest, encoding: .utf8).split(whereSeparator: \.isNewline)
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .map { try JSONDecoder().decode(Item.self, from: Data($0.utf8)) }
        let only = args.string("only").map { Set($0.split(separator: ",").map(String.init)) }
        for item in items where only?.contains(item.id) ?? true {
            let url = item.audio.hasPrefix("/") ? URL(filePath: item.audio)
                : manifest.deletingLastPathComponent().appending(path: item.audio)
            let audio = try AudioFileLoader.load(url)
            PerfRecorder.shared.reset()
            let start = Timestamp.now()
            // --normalize: the post-call input (VADInputNormalizer AGC); --exclusive: non-overlapping Nemotron turns
            // (CallFinalPass.diarize).
            var (turns, probs, latency) = try await diarize(diarizer, args.flag("normalize") ? CallFinalPass.diarizationInput(audio) : audio)
            if args.flag("exclusive"), let probs { turns = NemotronDiarizer.exclusiveTurns(probs, bridge: args.double("bridge", default: 0)) }
            let ms = start.milliseconds(to: .now())
            let seconds = Double(audio.count) / 16_000
            try rttm(turns, uri: item.id).write(to: out.appending(path: "\(item.id).rttm"), atomically: true, encoding: .utf8)
            let step = PerfRecorder.shared.snapshot()["diarization.nemotron_step_ms"]
            let info: [String: Any] = [
                "id": item.id, "audio_s": seconds, "compute_ms": ms, "ms_per_audio_s": ms / seconds,
                "latency_p50_s": latency + (step?.p50 ?? 0) / 1000, "latency_p95_s": latency + (step?.p95 ?? 0) / 1000,
                "speakers": Set(turns.map(\.speaker)).count, "step_ms_p50": step?.p50 ?? 0, "step_ms_p95": step?.p95 ?? 0,
                "steps": step?.count ?? 0, "args": CommandLine.arguments.dropFirst().joined(separator: " "),
            ]
            try JSONSerialization.data(withJSONObject: info, options: [.sortedKeys])
                .write(to: out.appending(path: "\(item.id).json"))
            if args.flag("dump-probs"), let probs {
                let flat = probs.flatMap { $0 }
                try flat.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: out.appending(path: "\(item.id).f32"))
            }
            print(String(format: "%@: %.0f s audio in %.1f s (RTFx %.1f), %d speakers, step p50 %.1f / p95 %.1f ms",
                         item.id, seconds, ms / 1000, seconds * 1000 / ms, Set(turns.map(\.speaker)).count,
                         step?.p50 ?? 0, step?.p95 ?? 0))
        }
    }
}

/// FTS5 search latency: N synthetic calls × M turns built from real references, then random word queries.
///   soroka-bench search --manifest Bench/manifests/golos_farfield_test.jsonl [--calls 1000] [--turns 300]
enum SearchSuite {
    static func run(_ args: Arguments) throws {
        let sentences = try ManifestItem.load(URL(filePath: try args.require("manifest"))).compactMap(\.refText)
        let calls = args.int("calls", default: 1000), turnsPerCall = args.int("turns", default: 300)
        let url = FileManager.default.temporaryDirectory.appending(path: "soroka-search-\(UUID().uuidString).sqlite")
        defer { try? FileManager.default.removeItem(at: url) }
        let index = try CallIndex(url: url)
        var rng = SystemRandomNumberGenerator()
        let build = Timestamp.now()
        for c in 0..<calls {
            let segments = (0..<turnsPerCall).map { i in
                TranscriptSegment(speaker: i % 2 == 0 ? .me : .remote(i % 3), start: Double(i) * 10, end: Double(i) * 10 + 8,
                                  text: sentences.randomElement(using: &rng)!)
            }
            try index.index(CallTranscript(startedAt: Date(), duration: Double(turnsPerCall) * 10, app: "bench",
                                           language: .ru, engine: "synthetic", segments: segments))
            if c % 200 == 199 { print("indexed \(c + 1) calls") }
        }
        print(String(format: "index built in %.1f s, %.0f MB", build.milliseconds(to: .now()) / 1000,
                     Double((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) / 1_048_576))
        let words = sentences.flatMap { $0.split(separator: " ").map(String.init) }.filter { $0.count >= 5 }
        PerfRecorder.shared.reset()
        for _ in 0..<200 {
            let query = (0..<Int.random(in: 1...2, using: &rng)).map { _ in String(words.randomElement(using: &rng)!.prefix(6)) }
                .joined(separator: " ")
            let start = Timestamp.now()
            _ = try index.search(query)
            PerfRecorder.shared.record("storage.search_ms", start.milliseconds(to: .now()))
        }
        Output.printSummary(PerfRecorder.shared.snapshot())
    }
}

/// Calls list load: N synthetic stored calls × M segments. "full" = decode every transcript (the list before
/// metadata, all on the main thread); "migrate" = first `listMetadata` (files → index, once after the update);
/// "warm" = later loads (index only); "main" = what is left on the main actor (publishing the list).
///   soroka-bench calls-list [--calls 1000] [--segments 300] [--repeat 3]
enum CallsListSuite {
    static func run(_ args: Arguments) throws {
        let calls = args.int("calls", default: 1000), perCall = args.int("segments", default: 300)
        let repeats = args.int("repeat", default: 3)
        let dir = FileManager.default.temporaryDirectory.appending(path: "soroka-calls-list-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = CallStore(directory: dir)
        let words = ["созвон", "релиз", "пятница", "отчёт", "бюджет", "дизайн", "сервер", "клиент", "договор", "задача",
                     "сегодня", "обсудим", "нужно", "сделать", "проверить", "отправить", "команда", "встреча", "план", "итог"]
        var rng = SystemRandomNumberGenerator()
        for c in 0..<calls {
            let segments = (0..<perCall).map { i in
                TranscriptSegment(speaker: i % 2 == 0 ? .me : .remote(i % 3), start: Double(i) * 10, end: Double(i) * 10 + 8,
                                  text: (0..<14).map { _ in words.randomElement(using: &rng)! }.joined(separator: " "))
            }
            try store.save(CallTranscript(startedAt: Date(timeIntervalSinceNow: -Double(c) * 3600), duration: Double(perCall) * 10,
                                          app: "Zoom", language: .ru, engine: "synthetic", segments: segments))
        }
        print(String(format: "%d calls × %d segments, %.1f MB on disk", calls, perCall, Double(store.usage().bytes) / 1_048_576))
        for _ in 0..<repeats {
            let start = Timestamp.now()
            let list = store.list().compactMap { try? store.load($0) }.sorted { $0.startedAt > $1.startedAt }
            precondition(list.count == calls)
            PerfRecorder.shared.record("calls.list_full_ms", start.milliseconds(to: .now()))
        }
        for r in 0..<repeats {
            let index = try CallIndex(url: dir.appending(path: "index-\(r).sqlite"))
            var start = Timestamp.now()
            precondition(store.listMetadata(index: index).count == calls)
            PerfRecorder.shared.record("calls.list_migrate_ms", start.milliseconds(to: .now()))
            for _ in 0..<repeats {
                start = Timestamp.now()
                let list = store.listMetadata(index: index).map(\.placeholder)
                precondition(list.count == calls)
                PerfRecorder.shared.record("calls.list_warm_ms", start.milliseconds(to: .now()))
                start = Timestamp.now()
                let published = list.map(CallMetadata.init) // the main actor only assigns the array (+ this, if a view maps it)
                precondition(published.count == calls)
                PerfRecorder.shared.record("calls.list_main_ms", start.milliseconds(to: .now()))
            }
        }
        Output.printSummary(PerfRecorder.shared.snapshot().filter { $0.key.hasPrefix("calls.") })
    }
}

/// Quiet speakers through the call paths. Manifest items are joined into "calls" of `--group` utterances with
/// `--gap` s pauses (gap filled with white noise at `--gap-db` dBFS) and fed to `CallTranscriber` (Silero VAD →
/// segment → ASR, the live "Собеседники" path) and, with `--diarize`, to the post-call pass (pyannote →
/// `CallFinalPass`). `--normalize 0` turns `VADInputNormalizer` off (before), default on. One hypothesis per call
/// → hypotheses.jsonl (live) / final/hypotheses.jsonl (post-call), scored by `scripts/score.py`.
///   soroka-bench call-vad --manifest … --engine parakeet --model … --compute ane --vad <silero> [--diarize <dir>]
/// `--noise-only true`: 60 s each of digital silence and synthetic noise (white −70/−55/−45, brown −50 dBFS) →
/// VAD speech frames % and words emitted (false speech).
enum CallVADSuite {
    static func run(_ args: Arguments) async throws {
        let engine = try EngineFactory.make(args)
        try await engine.prepare()
        let normalize = args.string("normalize", default: "1") != "0"
        let vadPath = try args.require("vad")
        var diarizer: (@Sendable ([Float]) async throws -> [SpeakerTurn])?  // PyannoteDiarizer (Core AI only)
        if let path = args.string("diarize") {
            guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
            let model = try await PyannoteDiarizer(directory: URL(filePath: path))
            diarizer = { try await model.diarize($0) }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var rng = SplitMix(seed: 7)

        func transcribe(_ audio: [Float]) async throws -> (live: String, final: String?, speechFrames: Double) {
            let transcriber = CallTranscriber(speaker: .others, engine: engine, vad: try await SileroVAD(modelURL: URL(filePath: vadPath)),
                                              language: .ru, normalizeVADInput: normalize)
            let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
            for start in stride(from: 0, to: audio.count, by: 1_600) {
                continuation.yield(AudioChunk(samples: Array(audio[start..<min(start + 1_600, audio.count)]), startSample: start))
            }
            continuation.finish()
            let live = try await transcriber.run(stream).map(\.text).joined(separator: " ")
            let frames = await transcriber.vadFrames, speechFrames = await transcriber.speechFrames
            var final: String?
            if let diarizer {
                let turns = try await diarizer(normalize ? CallFinalPass.diarizationInput(audio) : audio)
                final = try await CallFinalPass.transcribeByTurns(audio, turns: turns, engine: engine, language: .ru)
                    .map(\.text).joined(separator: " ")
            }
            return (live, final, Double(speechFrames) / Double(max(1, frames)))
        }

        if args.flag("noise-only") {
            let n = 60 * 16_000
            func white(_ db: Float) -> [Float] {
                let a = pow(10, db / 20) * Float(3).squareRoot() // uniform: rms = a/√3
                return (0..<n).map { _ in a * (Float(rng.unit()) * 2 - 1) }
            }
            func brown(_ db: Float) -> [Float] {
                var x: Float = 0
                var out = [Float](repeating: 0, count: n)
                for i in 0..<n { x = 0.995 * x + (Float(rng.unit()) * 2 - 1); out[i] = x }
                let rms = (out.reduce(0) { $0 + $1 * $1 } / Float(n)).squareRoot()
                let g = pow(10, db / 20) / rms
                for i in out.indices { out[i] *= g }
                return out
            }
            // Non-stationary: −30 dBFS clicks (5 ms bursts, ~3 per second) over a −70 dBFS floor; mains hum.
            var clicks = white(-70)
            for _ in 0..<180 {
                let at = Int(rng.unit() * Double(n - 80))
                for i in at..<at + 80 { clicks[i] += 0.0316 * 1.73 * (Float(rng.unit()) * 2 - 1) }
            }
            let hum = white(-75).enumerated().map { i, x in
                x + 0.003 * (sin(Float(i) * 2 * .pi * 50 / 16_000) + 0.5 * sin(Float(i) * 2 * .pi * 150 / 16_000))
            }
            let cases: [(String, [Float])] = [("silence", [Float](repeating: 0, count: n)), ("white-70", white(-70)),
                                              ("white-55", white(-55)), ("white-45", white(-45)), ("brown-50", brown(-50)),
                                              ("clicks-30", clicks), ("hum-50", hum)]
            for (name, audio) in cases {
                let r = try await transcribe(audio)
                let words = r.live.split(separator: " ").count, finalWords = r.final?.split(separator: " ").count ?? 0
                print("\(name) normalize=\(normalize ? 1 : 0) speech frames \(String(format: "%.2f", r.speechFrames * 100))% "
                      + "live words \(words) final words \(finalWords) \(r.live.prefix(60))")
            }
            return
        }

        let dir = try Output.directory(args, suite: "call-vad")
        let manifestURL = try ManifestItem.resolve(args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        let group = args.int("group", default: 10), gapSamples = Int(args.double("gap", default: 1.5) * 16_000)
        let gapAmplitude = pow(10, Float(args.double("gap-db", default: -90)) / 20) * Float(3).squareRoot()
        var live: [String] = [], final: [String] = []
        let start = Timestamp.now()
        for g in stride(from: 0, to: items.count, by: group) {
            let part = items[g..<min(g + group, items.count)]
            var audio: [Float] = []
            for item in part {
                audio += (0..<gapSamples).map { _ in gapAmplitude * (Float(rng.unit()) * 2 - 1) }
                audio += try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            }
            audio += (0..<gapSamples).map { _ in gapAmplitude * (Float(rng.unit()) * 2 - 1) }
            let ref = part.compactMap(\.refText).joined(separator: " ")
            let r = try await transcribe(audio)
            func record(_ hyp: String) -> String {
                let rec = HypothesisRecord(id: "call\(g / group)", engine: engine.descriptor.variantKey, lang: .ru,
                                           domain: part.first?.domain, hyp: hyp, ref: ref, refPunct: nil,
                                           audioSeconds: Double(audio.count) / 16_000, computeMs: 0)
                return String(decoding: (try? encoder.encode(rec)) ?? Data(), as: UTF8.self)
            }
            live.append(record(r.live))
            if let f = r.final { final.append(record(f)) }
            print("call \(g / group): speech frames \(Int(r.speechFrames * 100))%  \(r.live.prefix(80))")
        }
        try live.joined(separator: "\n").write(to: dir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        if !final.isEmpty {
            let finalDir = dir.appending(path: "final")
            try FileManager.default.createDirectory(at: finalDir, withIntermediateDirectories: true)
            try final.joined(separator: "\n").write(to: finalDir.appending(path: "hypotheses.jsonl"), atomically: true, encoding: .utf8)
        }
        print("\(live.count) calls in \(Int(start.milliseconds(to: .now()) / 1000)) s, normalize=\(normalize ? 1 : 0) → \(dir.path)")
    }
}

/// Deterministic generator for synthetic noise.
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
