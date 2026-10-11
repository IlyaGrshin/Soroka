import Foundation
import SorokaCore

/// One line of a dataset manifest (JSONL). Paths are relative to the manifest file or `$SOROKA_DATA`.
struct ManifestItem: Codable, Sendable {
    var id: String
    var audio: String
    var lang: Language
    var domain: String?
    var refText: String?
    var refPunctText: String?
    /// Developer dataset (captured on this Mac by the Debug app): the reference is the user's edit of the inserted
    /// text (`corrected`) or the inserted text left as is; `review` = "good" / "bad" from the review list.
    var corrected: Bool?
    var review: String?

    enum CodingKeys: String, CodingKey {
        case id, audio, lang, domain, refText = "ref_text", refPunctText = "ref_punct_text", corrected, review
    }

    /// Captured by the Debug app (Settings → Диагностика → «Сохранять звук и текст для бенча»).
    static var devDatasetDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "Soroka-Dev/dataset/dictation", directoryHint: .isDirectory)
    }

    /// `--manifest dev` → the developer dataset; a directory → every `manifest.jsonl` below it; else the file.
    static func resolve(_ argument: String) -> URL {
        argument == "dev" ? devDatasetDirectory : URL(filePath: argument)
    }

    static func load(_ url: URL) throws -> [Self] {
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue {
            return try loadDataset(url)
        }
        let decoder = JSONDecoder()
        return try String(contentsOf: url, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .map { try decoder.decode(Self.self, from: Data($0.utf8)) }
    }

    /// All `manifest.jsonl` under `directory` (developer dataset: one per day), audio made absolute. Items without a
    /// reference (field not readable / edits outside the dictated text) and items marked "bad" are skipped.
    static func loadDataset(_ directory: URL) throws -> [Self] {
        guard let walker = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil) else { return [] }
        var items: [Self] = []
        var skipped = 0
        for case let url as URL in walker where url.lastPathComponent == "manifest.jsonl" {
            for var item in try load(url) {
                guard let ref = item.refText, !ref.isEmpty, item.review != "bad" else {
                    skipped += 1
                    continue
                }
                item.audio = item.audioURL(relativeTo: url).path
                items.append(item)
            }
        }
        print("dev dataset \(directory.path): \(items.count) items (\(skipped) unlabeled/bad skipped)")
        return items.sorted { $0.id < $1.id }
    }

    func audioURL(relativeTo manifest: URL) -> URL {
        if audio.hasPrefix("/") { return URL(filePath: audio) }
        if let root = ProcessInfo.processInfo.environment["SOROKA_DATA"] {
            let candidate = URL(filePath: root).appending(path: audio)
            if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        return manifest.deletingLastPathComponent().appending(path: audio)
    }
}

/// Raw per-item output consumed by `Bench/scripts/score.py`.
struct HypothesisRecord: Codable {
    var id: String
    var engine: String
    var lang: Language
    var domain: String?
    var hyp: String
    var ref: String?
    var refPunct: String?
    var audioSeconds: Double
    var computeMs: Double

    enum CodingKeys: String, CodingKey {
        case id, engine, lang, domain, hyp, ref, refPunct = "ref_punct", audioSeconds = "audio_s", computeMs = "compute_ms"
    }

    /// One line of hypotheses.jsonl (sorted keys, slashes unescaped).
    func jsonLine() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try encoder.encode(self), as: UTF8.self)
    }
}
