import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaReference

/// Live speaker labelling for captions, simulated real time: the file is fed in `--chunk` second pieces (as the
/// process tap delivers them) and every confirmed span is stamped with how much audio had been fed when it was
/// emitted. Writes `<out>/<id>.rttm` (labels as shown live; they are never revised) and `<out>/<id>.json`
/// (per-frame label latency, compute per audio second). Score with `Bench/scripts/score_live_diar.py`.
///
///   soroka-bench live-diarize --manifest Bench/manifests/diar_ru.jsonl --out Bench/results/live_diar/<run>
///       --labeller nemotron  --nemotron-dir …/nemotron_diar [--nemotron-file nemotron_diar_very_low_pal6.aimodel] (the app's)
///       --labeller lseend    --lseend-dir …/ls_eend [--lseend-file ls_eend_ami_step_fp16.aimodel]
///       --labeller embedding --pyannote-dir …/pyannote [--compute cpu|ane] [--segmenter seg|vad --vad <silero>]
///       smoothing: [--min-turn 0.5] [--tolerance 0.2] [--max-pending 1.5] [--margin 0.1] [--threshold 0.5]
///       embedding: [--hop 0.5] [--latency 1.0] [--min-speech 1.0] [--min-new 2.0] [--min-update 2.0]
///                  [--new-speaker 0.35] [--update 0.45] [--max-speakers 4] [--vad-window 2.0]
enum LiveDiarizeSuite {
    struct Item: Decodable {
        var id: String
        var audio: String
        var rttm: String?
    }

    static func run(_ args: Arguments) async throws {
        let manifest = URL(filePath: try args.require("manifest"))
        let items = try String(contentsOf: manifest, encoding: .utf8).split(whereSeparator: \.isNewline)
            .map { try JSONDecoder().decode(Item.self, from: Data($0.utf8)) }
        let out = URL(filePath: try args.require("out"))
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let chunk = Int(args.double("chunk", default: 0.1) * 16_000)
        let only = args.string("only").map { Set($0.split(separator: ",").map(String.init)) }

        let smoothing = SpeakerTurnSmoother.Config(
            threshold: Float(args.double("threshold", default: 0.5)), minTurn: args.double("min-turn", default: 0.5),
            tolerance: args.double("tolerance", default: 0.2), maxPending: args.double("max-pending", default: 1.5),
            margin: Float(args.double("margin", default: 0.1)))
        let kind = args.string("labeller", default: "embedding")
        let makeLabeller: () async throws -> any LiveSpeakerLabeller
        if kind == "nemotron" {
            let nemotron = try await NemotronDiarizer(directory: URL(filePath: try args.require("nemotron-dir")),
                                                      file: args.string("nemotron-file", default: "nemotron_diar_very_low_pal6.aimodel"))
            makeLabeller = { try NemotronLabeller(diarizer: nemotron, smoothing: smoothing) }
        } else if #available(macOS 27, *) {
            makeLabeller = try await referenceLabellers(args, kind: kind, smoothing: smoothing)
        } else {
            throw ModelRuntime.unavailable()
        }

        var summary: [String] = []
        for item in items where only?.contains(item.id) ?? true {
            let url = item.audio.hasPrefix("/") ? URL(filePath: item.audio) : manifest.deletingLastPathComponent().appending(path: item.audio)
            let audio = try AudioFileLoader.load(url)
            let labeller = try await makeLabeller()
            PerfRecorder.shared.reset()
            var spans: [SpeakerSpan] = []
            var latencies: [Double] = []
            var computeMs = 0.0
            func collect(_ labels: LiveSpeakerLabels, fed: Double) {
                for span in labels.spans {
                    var t = span.start + 0.05
                    while t < span.end { latencies.append(fed - t); t += 0.1 }
                    if let last = spans.last, last.speaker == span.speaker, span.start - last.end < 0.05 {
                        spans[spans.count - 1].end = span.end
                    } else {
                        spans.append(span)
                    }
                }
            }
            var offset = 0
            while offset < audio.count {
                let piece = Array(audio[offset..<min(offset + chunk, audio.count)])
                offset += piece.count
                let started = Timestamp.now()
                let labels = try await labeller.feed(piece)
                computeMs += started.milliseconds(to: .now())
                collect(labels, fed: Double(offset) / 16_000)
            }
            let started = Timestamp.now()
            collect(try await labeller.finish(), fed: Double(audio.count) / 16_000)
            computeMs += started.milliseconds(to: .now())
            let seconds = Double(audio.count) / 16_000
            let rttm = spans.map { String(format: "SPEAKER %@ 1 %.3f %.3f <NA> <NA> S%d <NA> <NA>", item.id, $0.start, $0.end - $0.start, $0.speaker) }
            try (rttm.joined(separator: "\n") + "\n").write(to: out.appending(path: "\(item.id).rttm"), atomically: true, encoding: .utf8)
            let sorted = latencies.sorted()
            func pct(_ p: Double) -> Double { sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(Double(sorted.count) * p))] }
            let window = PerfRecorder.shared.snapshot()["live.labeller_window_ms"]
            let info: [String: Any] = [
                "id": item.id, "labeller": kind, "audio_s": seconds, "compute_ms": computeMs,
                "ms_per_audio_s": computeMs / seconds, "latency_p50_s": pct(0.5), "latency_p95_s": pct(0.95),
                "speakers": Set(spans.map(\.speaker)).count, "window_ms_p50": window?.p50 ?? 0, "window_ms_p95": window?.p95 ?? 0,
                "args": CommandLine.arguments.dropFirst(2).joined(separator: " "),
            ]
            try JSONSerialization.data(withJSONObject: info, options: [.sortedKeys]).write(to: out.appending(path: "\(item.id).json"))
            let line = String(format: "%@: %.0f s, %d speakers, %.1f ms per audio s, label latency P50 %.2f / P95 %.2f s",
                              item.id, seconds, Set(spans.map(\.speaker)).count, computeMs / seconds, pct(0.5), pct(0.95))
            print(line)
            summary.append(line)
        }
    }

    /// pyannote embeddings or LS-EEND (SorokaReference, Core AI only).
    @available(macOS 27, *)
    static func referenceLabellers(_ args: Arguments, kind: String, smoothing: SpeakerTurnSmoother.Config) async throws
        -> () async throws -> any LiveSpeakerLabeller {
        if kind == "lseend" {
            let lseend = try await LSEENDDiarizer(directory: URL(filePath: try args.require("lseend-dir")),
                                                  file: args.string("lseend-file", default: "ls_eend_ami_step_fp16.aimodel"))
            return { try LSEENDLabeller(diarizer: lseend, smoothing: smoothing) }
        }
        let pyannote = try await PyannoteDiarizer(directory: URL(filePath: try args.require("pyannote-dir")),
                                                  computeUnit: args.string("compute") == "ane" ? .neuralEngine : .cpu)
        var config = EmbeddingLabeller.Config()
        config.hop = args.double("hop", default: config.hop)
        config.latency = args.double("latency", default: config.latency)
        config.minSpeech = args.double("min-speech", default: config.minSpeech)
        config.minNewSpeech = args.double("min-new", default: config.minNewSpeech)
        config.minUpdateSpeech = args.double("min-update", default: config.minUpdateSpeech)
        config.clusters = OnlineSpeakerClusters.Config(newSpeaker: Float(args.double("new-speaker", default: 0.35)),
                                                      maxSpeakers: args.int("max-speakers", default: 4),
                                                      update: Float(args.double("update", default: 0.45)),
                                                      sharePair: Float(args.double("share-pair", default: 0.6)),
                                                      floor: Float(args.double("floor", default: 0.15)),
                                                      merge: Float(args.double("merge", default: 2)))
        config.smoothing = smoothing
        let segmenterVAD = args.string("segmenter") == "vad"
        let vadPath = args.string("vad")
        let vadWindow = args.double("vad-window", default: 2.0)
        return {
            guard segmenterVAD else { return EmbeddingLabeller(model: pyannote, config: config) }
            var vad: any VoiceActivityDetector = EnergyVAD()
            if let vadPath { vad = try await SileroVAD(modelURL: URL(filePath: vadPath)) }
            return EmbeddingLabeller(model: pyannote, segmenter: .vad(vad, window: vadWindow), config: config)
        }
    }
}
