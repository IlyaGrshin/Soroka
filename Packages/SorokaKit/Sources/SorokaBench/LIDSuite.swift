import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics

/// Spoken language ID (RU vs EN) from the two recognizers' confidence on the first `--durations` seconds of speech.
///   soroka-bench lid --ru-model <gigaam e2e_rnnt dir> --step-dir <…_fused> --en-model <parakeet_unified_en_*.aimodel>
///       --vad <silero> --manifest a.jsonl[,b.jsonl…] [--limit 100] [--durations 0.5,1,2,3] --out <dir>
/// Speech onset = first Silero speech frame (VAD input normalized) − 0.1 s; the cut ends once `d` seconds of speech
/// frames were seen (like the live decision window). Writes one row per (item, duration) with both recognizers'
/// `DecodeStats`, the identifier's decision and timings → `<out>/<stamp>-lid/features.jsonl`
/// (fit/score: `Bench/scripts/lid_eval.py`).
@available(macOS 27, *)
enum LIDSuite {
    struct Row: Encodable {
        var set: String
        var id: String
        var lang: Language
        var duration: Double
        var audioSeconds: Double
        var ru: DecodeStats?
        var en: DecodeStats?
        var ruChars: Int
        var enChars: Int
        var ruMs: Double
        var enMs: Double
        var decision: Language?
        var pRU: Double?
        var decideMs: Double?
    }

    static func run(_ args: Arguments) async throws {
        let ru = try GigaAMRNNTEngine(directory: URL(filePath: try args.require("ru-model")), encoderUnit: .neuralEngine,
                                      stepDirectory: args.string("step-dir").map { URL(filePath: $0) })
        try await ru.prepare()
        let enURL = URL(filePath: try args.require("en-model"))
        let en = try ParakeetEngine(modelURL: enURL, quantization: EngineFactory.quantization(from: enURL.lastPathComponent),
                                    encoderUnit: .neuralEngine)
        try await en.prepare()
        let lid = LanguageIdentifier(ru: ru, en: en)
        let vad = try await SileroVAD(modelURL: URL(filePath: try args.require("vad")))
        let durations = args.string("durations", default: "0.5,1,2,3").split(separator: ",").compactMap { Double($0) }
        let limit = args.int("limit", default: 100)
        let dir = try Output.directory(args, suite: "lid")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var lines: [String] = []
        for path in try args.require("manifest").split(separator: ",").map(String.init) {
            let manifest = URL(filePath: path)
            let set = manifest.deletingPathExtension().lastPathComponent
            var correct: [Double: (Int, Int)] = [:]
            for item in try ManifestItem.load(manifest).prefix(limit) {
                let audio = try AudioFileLoader.load(item.audioURL(relativeTo: manifest))
                let marks = try await speechMarks(audio, vad: vad)
                for d in durations {
                    guard let cut = window(audio, marks: marks, speech: d) else { continue }
                    var row = Row(set: set, id: item.id, lang: item.lang, duration: d, audioSeconds: Double(cut.count) / 16_000,
                                  ruChars: 0, enChars: 0, ruMs: 0, enMs: 0)
                    var start = Timestamp.now()
                    if let r = try await ru.transcribeWithStats(cut) { row.ru = r.stats; row.ruChars = r.text.count }
                    row.ruMs = start.milliseconds(to: .now())
                    start = Timestamp.now()
                    let e = try await en.transcribeWithStats(cut)
                    row.en = e.stats
                    row.enChars = e.text.count
                    row.enMs = start.milliseconds(to: .now())
                    start = Timestamp.now()
                    let decision = try await lid.identify(cut)
                    row.decideMs = start.milliseconds(to: .now())
                    row.decision = decision.language
                    row.pRU = decision.probabilityRU
                    PerfRecorder.shared.record("lid.decide_ms[\(d)]", row.decideMs ?? 0)
                    var c = correct[d] ?? (0, 0)
                    c.1 += 1
                    if decision.language == item.lang { c.0 += 1 }
                    correct[d] = c
                    lines.append(String(decoding: try encoder.encode(row), as: UTF8.self))
                }
            }
            for d in durations.sorted() {
                if let c = correct[d] {
                    print(String(format: "%@ %.1f s: %d/%d correct (%.1f%%)", set, d, c.0, c.1, 100 * Double(c.0) / Double(max(1, c.1))))
                }
            }
        }
        try lines.joined(separator: "\n").write(to: dir.appending(path: "features.jsonl"), atomically: true, encoding: .utf8)
        Output.printSummary(PerfRecorder.shared.snapshot().filter { $0.key.hasPrefix("lid.") })
        print("→ \(dir.path)")
    }

    /// Per VAD frame (512 samples): speech or not.
    static func speechMarks(_ audio: [Float], vad: SileroVAD) async throws -> [Bool] {
        await vad.reset()
        var normalizer = VADInputNormalizer()
        var marks: [Bool] = []
        var at = 0
        while at + vad.frameSize <= audio.count {
            let p = try await vad.speechProbability(normalizer.process(Array(audio[at..<at + vad.frameSize])))
            marks.append(p >= 0.5)
            at += vad.frameSize
        }
        return marks
    }

    /// Audio from 0.1 s before the first speech frame until `speech` seconds of speech frames; nil if shorter.
    static func window(_ audio: [Float], marks: [Bool], speech: Double) -> [Float]? {
        guard let first = marks.firstIndex(of: true) else { return nil }
        let need = Int((speech * 16_000 / 512).rounded(.up))
        var seen = 0
        for i in first..<marks.count where marks[i] {
            seen += 1
            if seen >= need {
                let from = max(0, first * 512 - 1_600), to = min(audio.count, (i + 1) * 512)
                return Array(audio[from..<to])
            }
        }
        return nil
    }
}
