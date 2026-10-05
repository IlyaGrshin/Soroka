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

    enum CodingKeys: String, CodingKey {
        case id, audio, lang, domain, refText = "ref_text", refPunctText = "ref_punct_text"
    }

    static func load(_ url: URL) throws -> [ManifestItem] {
        let decoder = JSONDecoder()
        return try String(contentsOf: url, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .map { try decoder.decode(ManifestItem.self, from: Data($0.utf8)) }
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
}
