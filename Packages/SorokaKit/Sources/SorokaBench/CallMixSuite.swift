import Foundation
import SorokaAudio
import SorokaCalls
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaReference

/// Simulated RU/EN calls (`Bench/scripts/make_mixed_calls.py`): the live per-channel path (`CallTranscriber`), the
/// post-call pass (diarization → per-speaker language → per-turn recognition) and, with `--captions true`, auto-language
/// live captions of the app channel with Nemotron live speaker labels (fed chunk by chunk, as fast as possible).
///   soroka-bench call-mix --manifest Bench/manifests/calls_mix.jsonl --vad <silero>
///       --asr auto --ru-model <gigaam e2e_rnnt dir> --step-dir <…_fused> --en-model <parakeet_unified_en_*.aimodel>
///       | --asr ultra --ultra-model <parakeet_ultra_fp16.aimodel>
///       --diarizer nemotron --nemotron-dir <dir> | --diarizer pyannote --pyannote-dir <dir>
///       [--lid-window 30] [--captions true] [--only id,id] --out <dir>
/// Writes `<call>.json` (live/final segments with language, caption events, timings); score with
/// `Bench/scripts/score_call_mix.py <run>`.
enum CallMixSuite {
    struct Item: Decodable { var id: String; var kind: String; var app: String; var mic: String; var ref: String }

    struct Segment: Encodable {
        var speaker: String
        var start: Double
        var end: Double
        var text: String
        var language: Language?
        init(_ s: TranscriptSegment) {
            speaker = s.speaker.key
            start = s.start
            end = s.end
            text = s.text
            language = s.language
        }
    }

    struct Caption: Encodable {
        /// Audio time (s) when the update was produced.
        var t: Double
        var language: Language?
        var committed: String
        /// Start times of committed words (RU captions).
        var wordStarts: [Double]
        var clear: Bool
    }

    struct Result: Encodable {
        var id: String
        var kind: String
        var audioSeconds: Double
        var live: [Segment]
        var final: [Segment]
        var captions: [Caption]
        var liveMs: Double
        var diarizeMs: Double
        var finalAsrMs: Double
        var captionsMs: Double
        var turns: Int
    }

    static func run(_ args: Arguments) async throws {
        let manifest = URL(filePath: try args.require("manifest"))
        let items = try String(contentsOf: manifest, encoding: .utf8).split(whereSeparator: \.isNewline)
            .map { try JSONDecoder().decode(Item.self, from: Data($0.utf8)) }
        let vadURL = URL(filePath: try args.require("vad"))
        let asr = args.string("asr", default: "auto")
        var recognizers: CallRecognizers
        var ru: GigaAMRNNTEngine?, en: ParakeetEngine?
        if asr == "ultra" {
            let url = URL(filePath: try args.require("ultra-model"))
            let ultra = try ParakeetEngine(modelURL: url, quantization: EngineFactory.quantization(from: url.lastPathComponent))
            recognizers = CallRecognizers(ru: nil, en: nil, fallback: ultra)
        } else {
            if let dir = args.string("ru-model") {
                ru = try GigaAMRNNTEngine(directory: URL(filePath: dir), stepDirectory: args.string("step-dir").map { URL(filePath: $0) })
            }
            if let path = args.string("en-model") {
                let url = URL(filePath: path)
                en = try ParakeetEngine(modelURL: url, quantization: EngineFactory.quantization(from: url.lastPathComponent))
            }
            recognizers = CallRecognizers(ru: ru, en: en)
        }
        try await recognizers.prepare()
        let diarizerName = args.string("diarizer", default: "nemotron")
        var nemotron: NemotronDiarizer?
        var pyannote: (@Sendable ([Float]) async throws -> [SpeakerTurn])?  // PyannoteDiarizer (Core AI only)
        switch diarizerName {
        case "nemotron":
            nemotron = try await NemotronDiarizer(directory: URL(filePath: try args.require("nemotron-dir")),
                                                  file: args.string("nemotron-file", default: "nemotron_diar_offline_fp16.aimodel"))
        case "pyannote":
            guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
            let model = try await PyannoteDiarizer(directory: URL(filePath: try args.require("pyannote-dir")))
            pyannote = { try await model.diarize($0) }
        default: break
        }
        let captions = args.flag("captions") && ru != nil && en != nil
        var liveLabelModel: NemotronDiarizer?
        if captions, let dir = args.string("nemotron-dir") {
            liveLabelModel = try await NemotronDiarizer(directory: URL(filePath: dir), file: "nemotron_diar_very_low_pal6.aimodel")
        }
        let lidWindow = args.double("lid-window", default: 30)
        let only = args.string("only").map { Set($0.split(separator: ",").map(String.init)) }
        let dir = try Output.directory(args, suite: "call-mix")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var totalAudio = 0.0, totalDiar = 0.0, totalAsr = 0.0
        for item in items where only?.contains(item.id) ?? true {
            func url(_ p: String) -> URL { p.hasPrefix("/") ? URL(filePath: p) : manifest.deletingLastPathComponent().appending(path: p) }
            let app = try AudioFileLoader.load(url(item.app)), mic = try AudioFileLoader.load(url(item.mic))
            let seconds = Double(max(app.count, mic.count)) / 16_000

            // Live: one transcriber per channel, each with its own language state.
            func engine() -> any ASREngine {
                asr == "ultra" ? recognizers.fallback! : LanguageRoutedEngine(recognizers)
            }
            var start = Timestamp.now()
            let me = CallTranscriber(speaker: .me, engine: engine(), vad: try await SileroVAD(modelURL: vadURL), language: nil)
            let others = CallTranscriber(speaker: .others, engine: engine(), vad: try await SileroVAD(modelURL: vadURL), language: nil)
            async let a = me.run(stream(mic))
            async let b = others.run(stream(app))
            let live = try await a + b
            let liveMs = start.milliseconds(to: .now())

            // Post-call pass on the app channel.
            start = Timestamp.now()
            var turns: [SpeakerTurn] = []
            if let nemotron {
                turns = try await CallFinalPass.diarize(app, nemotron: nemotron)
            } else if let pyannote {
                turns = try await pyannote(CallFinalPass.diarizationInput(app))
            }
            let diarizeMs = start.milliseconds(to: .now())
            start = Timestamp.now()
            var final: [TranscriptSegment] = []
            if !turns.isEmpty {
                final = try await CallFinalPass.transcribeByTurns(app, turns: turns, recognizers: recognizers, lidWindow: lidWindow)
            }
            let asrMs = start.milliseconds(to: .now())

            // Auto captions of the app channel.
            var events: [Caption] = []
            start = Timestamp.now()
            if captions, let ru, let en {
                var config = LiveCaptions.AutoLanguage(ru: ru, en: en, streamVAD: try await SileroVAD(modelURL: vadURL),
                                                       speechVAD: try await SileroVAD(modelURL: vadURL))
                config.hop = args.double("hop", default: 0.32)
                let mode = args.string("captions-mode", default: "auto")
                let live = mode == "en" ? LiveCaptions(engine: en) : mode == "ru" ? LiveCaptions(engine: ru, hop: config.hop, vad: config.streamVAD)
                    : LiveCaptions(auto: config)
                if mode == "en" { try await en.prepareStreaming(.ms560) }
                let labeller = try liveLabelModel.map { try NemotronLabeller(diarizer: $0) }
                let (chunks, continuation) = AsyncStream<AudioChunk>.makeStream()
                let collector = CaptionCollector()
                let task = Task {
                    try await live.run(chunks) { update in await collector.add(update) }
                }
                for from in stride(from: 0, to: app.count, by: 1_600) {
                    let piece = Array(app[from..<min(from + 1_600, app.count)])
                    if let labeller {
                        let labels = try await labeller.feed(piece)
                        await live.addSpeakerLabels(labels)
                    }
                    await collector.setTime(Double(from + piece.count) / 16_000)
                    continuation.yield(AudioChunk(samples: piece, startSample: from))
                    await collector.waitFor(chunks: from / 1_600 + 1, live: live)
                }
                continuation.finish()
                try await task.value
                events = await collector.events
            }
            let captionsMs = start.milliseconds(to: .now())
            let result = Result(id: item.id, kind: item.kind, audioSeconds: seconds, live: live.map(Segment.init),
                                final: final.map(Segment.init), captions: events, liveMs: liveMs, diarizeMs: diarizeMs,
                                finalAsrMs: asrMs, captionsMs: captionsMs, turns: turns.count)
            try encoder.encode(result).write(to: dir.appending(path: "\(item.id).json"))
            totalAudio += Double(app.count) / 16_000
            totalDiar += diarizeMs
            totalAsr += asrMs
            print(String(format: "%@: %.0f s, live %.1f s, diarize %.2f s (%d turns), final ASR %.1f s, captions %.1f s",
                         item.id, seconds, liveMs / 1000, diarizeMs / 1000, turns.count, asrMs / 1000, captionsMs / 1000))
        }
        print(String(format: "post-call per hour of app audio: diarize %.1f s + ASR %.1f s", totalDiar / 1000 / totalAudio * 3600,
                     totalAsr / 1000 / totalAudio * 3600))
        Output.printSummary(PerfRecorder.shared.snapshot().filter { $0.key.hasPrefix("lid.") || $0.key.hasPrefix("live.lid") })
        print("→ \(dir.path)")
    }

    static func stream(_ audio: [Float]) -> AsyncStream<AudioChunk> {
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        for start in stride(from: 0, to: audio.count, by: 1_600) {
            continuation.yield(AudioChunk(samples: Array(audio[start..<min(start + 1_600, audio.count)]), startSample: start))
        }
        continuation.finish()
        return stream
    }
}

/// Collects caption updates with the audio time at which they were produced; lets the feeder wait until each
/// chunk was consumed (labels then reach the captions before the next chunk, like in real time).
actor CaptionCollector {
    private(set) var events: [CallMixSuite.Caption] = []
    private var time = 0.0

    func setTime(_ t: Double) { time = t }

    func add(_ u: LiveCaptions.Update) {
        events.append(CallMixSuite.Caption(t: time, language: u.language, committed: u.committed,
                                           wordStarts: u.words.map(\.start),
                                           clear: u.committed.isEmpty && u.volatile.isEmpty))
    }

    func waitFor(chunks: Int, live: LiveCaptions) async {
        while await live.consumedChunks < chunks { try? await Task.sleep(for: .milliseconds(1)) }
    }
}
