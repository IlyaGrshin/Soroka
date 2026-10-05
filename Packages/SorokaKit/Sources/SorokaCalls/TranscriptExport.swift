import Foundation

public enum ExportFormat: String, Sendable, CaseIterable {
    case markdown = "md", text = "txt", srt, vtt = "vtt", json
}

public enum TranscriptExport {
    public static func render(_ t: CallTranscript, as format: ExportFormat) throws -> String {
        switch format {
        case .markdown:
            var lines = ["# Звонок \(dateString(t.startedAt))", "",
                         "Длительность: \(clock(t.duration))\(t.app.map { " · \($0)" } ?? "")", ""]
            if let summary = t.summary, !summary.isEmpty { lines += ["## Кратко", "", summary, ""] }
            lines += ["## Расшифровка", ""]
            for turn in t.turns { lines.append("**\(turn.speaker.label)** [\(clock(turn.start))]: \(turn.text)") ; lines.append("") }
            return lines.joined(separator: "\n")
        case .text:
            return t.turns.map { "[\(clock($0.start))] \($0.speaker.label): \($0.text)" }.joined(separator: "\n")
        case .srt:
            return t.segments.enumerated().map { i, s in
                "\(i + 1)\n\(timecode(s.start, ",")) --> \(timecode(s.end, ","))\n\(s.speaker.label): \(s.text)\n"
            }.joined(separator: "\n")
        case .vtt:
            return "WEBVTT\n\n" + t.segments.map { s in
                "\(timecode(s.start, ".")) --> \(timecode(s.end, "."))\n<v \(s.speaker.label)>\(s.text)\n"
            }.joined(separator: "\n")
        case .json:
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            encoder.dateEncodingStrategy = .iso8601
            return String(decoding: try encoder.encode(t), as: UTF8.self)
        }
    }

    static func clock(_ s: Double) -> String {
        let total = Int(s.rounded(.down))
        return total >= 3600 ? String(format: "%d:%02d:%02d", total / 3600, total / 60 % 60, total % 60)
                             : String(format: "%02d:%02d", total / 60, total % 60)
    }

    static func timecode(_ s: Double, _ separator: String) -> String {
        let ms = Int((s * 1000).rounded())
        return String(format: "%02d:%02d:%02d%@%03d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, separator, ms % 1000)
    }

    static func dateString(_ d: Date) -> String {
        d.formatted(.dateTime.day().month(.wide).year().hour().minute().locale(Locale(identifier: "ru_RU")))
    }
}
