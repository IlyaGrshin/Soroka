import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaPipelines
import SorokaCalls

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
        let manifestURL = URL(filePath: try args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        let engine = try EngineFactory.make(args)
        try await engine.prepare()
        PerfRecorder.shared.reset()

        let dir = try Output.directory(args, suite: "asr")
        var lines: [String] = []
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        for (index, item) in items.enumerated() {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            let start = Timestamp.now()
            let result = try await engine.transcribe(audio, language: item.lang)
            let ms = start.milliseconds(to: .now())
            let record = HypothesisRecord(id: item.id, engine: engine.descriptor.variantKey, lang: item.lang,
                                          domain: item.domain, hyp: result.text, ref: item.refText,
                                          refPunct: item.refPunctText, audioSeconds: result.audioDuration, computeMs: ms)
            lines.append(String(decoding: try encoder.encode(record), as: UTF8.self))
            if args.flag("verbose") || index < 3 { print("[\(item.id)] \(result.text)") }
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
        let manifestURL = URL(filePath: try args.require("manifest"))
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

        for round in 0..<(warmup + repeats) {
            if round == warmup { PerfRecorder.shared.reset() }
            for item in items {
                let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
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
                let pipeline = DictationPipeline(engine: engine, source: source, vad: vad, turnDetector: turnDetector,
                                                 options: options)
                var trace = TraceContext(labels: ["item": item.id])
                trace.mark(.hotkeyDown)
                trace.mark(.hotkeyCallback)
                let events = try await pipeline.begin(trace: trace)
                // Streaming insertion KPI: segment cut (pause detected) → final text ready to insert.
                let consumer = Task { () -> [DictationSegment] in
                    var segments: [DictationSegment] = []
                    for await event in events {
                        if case .segment(let segment) = event {
                            let now = Timestamp.now()
                            PerfRecorder.shared.record("dictation.segment_ready_ms", segment.cutAt.milliseconds(to: now))
                            // Commit latency while the key is held: end of speech → final segment text ready.
                            if !segment.atRelease {
                                PerfRecorder.shared.record("dictation.speech_end_to_segment_ms",
                                                           segment.speechEndedAt.milliseconds(to: now))
                            }
                            segments.append(segment)
                        }
                    }
                    return segments
                }
                // Wait until the file has been fully replayed, then "release" the key.
                // Users release the key some time after they stop talking: --release-delay (ms, default 0)
                // keeps feeding silence after the clip before the release.
                let releaseDelay = args.double("release-delay", default: 0) / 1000
                let duration = AudioFormat.duration(ofSamples: audio.count) / args.double("speed", default: 1)
                try await Task.sleep(for: .seconds(duration + releaseDelay))
                var release = TraceContext()
                release.mark(.hotkeyUp)
                let result = try await pipeline.end(trace: release)
                let segments = await consumer.value
                PerfRecorder.shared.record("dictation.segments_per_item", Double(result.segments))
                if round == warmup + repeats - 1 {
                    let record: [String: Any] = [
                        "id": item.id, "text": result.text, "raw_text": result.rawText, "ref": item.refText,
                        "ref_punct": item.refPunctText ?? "", "samples": audio.count,
                        "segments": segments.map { ["index": $0.index, "text": $0.text, "start": $0.range.lowerBound,
                                                    "end": $0.range.upperBound, "at_release": $0.atRelease,
                                                    "turn": $0.turnCommit] },
                    ]
                    let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .withoutEscapingSlashes])
                    dump.append(String(decoding: data, as: UTF8.self))
                }
                var finished = result.trace
                finished.mark(.inserted)
                PerfRecorder.shared.record(finished)
                if round == warmup + repeats - 1, args.flag("verbose") { print("[\(item.id)] \(result.text)") }
            }
        }
        try dump.joined(separator: "\n").write(to: dir.appending(path: "segments.jsonl"), atomically: true, encoding: .utf8)
        let report = PerfReport(suite: "perf-dictation", environment: Output.environment(args),
                                labels: ["engine": engine.descriptor.variantKey, "incremental": String(incremental),
                                         "speculative": String(!args.flag("no-speculative")),
                                         "vad": args.string("vad", default: "energy"),
                                         "release_delay_ms": args.string("release-delay", default: "0"),
                                         "smart_turn": args.string("smart-turn") == nil ? "off" :
                                             "t=\(args.string("turn-threshold", default: "0.7")) check=\(args.string("turn-pause", default: "0.2")) incomplete=\(args.string("incomplete-pause", default: "min"))",
                                         "manifest": manifestURL.lastPathComponent],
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

/// Live-caption quality/compute: stream each file through Parakeet Unified's buffered streaming encoder
/// (as fast as possible, 160 ms feeds) and score the streamed transcript; `live.hop_ms` is compute per hop
/// (must stay below the hop duration; user-visible latency ≈ lookahead + hop compute).
///   soroka-bench asr-stream --model …/parakeet_unified_en_fp16.aimodel --latency 560ms --manifest … --out dir
enum StreamSuite {
    static func run(_ args: Arguments) async throws {
        if args.string("engine") == "gigaam-rnnt" { return try await GigaAMStreamSuite.run(args) }
        let manifestURL = URL(filePath: try args.require("manifest"))
        let items = try ManifestItem.load(manifestURL)
        let model = URL(filePath: try args.require("model"))
        let engine = try ParakeetEngine(modelURL: model, quantization: EngineFactory.quantization(from: model.lastPathComponent),
                                        encoderUnit: EngineFactory.computeUnit(args.string("compute")) ?? .neuralEngine)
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
        for (index, item) in items.enumerated() {
            let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifestURL))
            let stream = try await engine.makeStream(latency)
            let start = Timestamp.now()
            var position = 0
            while position < audio.count {
                let end = min(position + 2560, audio.count)
                _ = try await stream.feed(Array(audio[position..<end]))
                position = end
            }
            _ = try await stream.finish()
            let ms = start.milliseconds(to: .now())
            let text = stream.text.trimmingCharacters(in: .whitespaces)
            let record = HypothesisRecord(id: item.id, engine: variant, lang: item.lang, domain: item.domain, hyp: text,
                                          ref: item.refText, refPunct: item.refPunctText,
                                          audioSeconds: AudioFormat.duration(ofSamples: audio.count), computeMs: ms)
            lines.append(String(decoding: try encoder.encode(record), as: UTF8.self))
            if args.flag("verbose") || index < 3 { print("[\(item.id)] \(text)") }
        }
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
        let manifestURL = URL(filePath: try args.require("manifest"))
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
    static func run(_ args: Arguments) {
        let calls = CallDetector.activeCalls()
        print(calls.isEmpty ? "no active calls" : calls.map { "\($0.bundleID) pid=\($0.pid)" }.joined(separator: "\n"))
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
            let diarizer = try await PyannoteDiarizer(directory: URL(filePath: dir))
            let turns = try await diarizer.diarize(system.samples)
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

/// Offline diarization of one file → RTTM (compare with the Python reference via pyannote.metrics).
///   soroka-bench diarize --dir Tools/convert/diarization/out/pyannote --audio x.wav --rttm out.rttm
enum DiarizeSuite {
    static func run(_ args: Arguments) async throws {
        let dir = URL(filePath: try args.require("dir"))
        let audioURL = URL(filePath: try args.require("audio"))
        let audio = try AudioFileLoader.load(audioURL)
        let start = Timestamp.now()
        let turns: [SpeakerTurn]
        if args.string("engine") == "ls-eend" {
            turns = try await LSEENDDiarizer(directory: dir, file: args.string("file", default: "ls_eend_dih3_step_fp16.aimodel"))
                .diarize(audio)
        } else {
            turns = try await PyannoteDiarizer(directory: dir).diarize(audio)
        }
        let ms = start.milliseconds(to: .now())
        let uri = audioURL.deletingPathExtension().lastPathComponent
        let rttm = turns.map { String(format: "SPEAKER %@ 1 %.3f %.3f <NA> <NA> SPEAKER_%02d <NA> <NA>", uri, $0.start, $0.end - $0.start, $0.speaker) }
        try (rttm.joined(separator: "\n") + "\n").write(to: URL(filePath: try args.require("rttm")), atomically: true, encoding: .utf8)
        let seconds = Double(audio.count) / 16_000
        print(String(format: "%d turns, %d speakers, %.1f s audio in %.0f ms (RTFx %.1f)", turns.count,
                     Set(turns.map(\.speaker)).count, seconds, ms, seconds * 1000 / ms))
        Output.printSummary(PerfRecorder.shared.snapshot().filter { $0.key.hasPrefix("diarization.") })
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
