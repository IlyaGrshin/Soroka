import Foundation

public enum ExportFormat: String, Sendable, CaseIterable {
    case markdown = "md", text = "txt", srt, vtt = "vtt", json

    /// Menu title.
    public var title: String {
        switch self {
        case .markdown: "Markdown"
        case .text: String(localized: "Текст", bundle: .module, comment: "Export format: plain text")
        case .srt: String(localized: "Субтитры SRT", bundle: .module, comment: "Export format")
        case .vtt: String(localized: "Субтитры WebVTT", bundle: .module, comment: "Export format")
        case .json: "JSON"
        }
    }
}

/// Exports use the call's speaker names (`CallTranscript.name(of:)`), so renamed speakers appear renamed.
public enum TranscriptExport {
    public static func render(_ t: CallTranscript, as format: ExportFormat) throws -> String {
        switch format {
        case .markdown:
            let heading = t.title.flatMap { $0.isEmpty ? nil : $0 }
            let defaultHeading = String(localized: "Звонок \(dateString(t.startedAt))", bundle: .module, comment: "Exported call heading with its date")
            var lines = ["# \(heading ?? defaultHeading)", ""]
            if heading != nil { lines += [dateString(t.startedAt), ""] }
            let duration = String(localized: "Длительность: \(clock(t.duration))", bundle: .module, comment: "Exported call duration, h:mm:ss")
            lines += [duration + (t.app.map { " · \($0)" } ?? ""), ""]
            if let summary = t.summary, !summary.isEmpty { lines += ["## " + String(localized: "Кратко", bundle: .module, comment: "Heading of the call summary"), "", summary, ""] }
            lines += ["## " + String(localized: "Расшифровка", bundle: .module, comment: "Heading of the call transcript"), ""]
            for turn in t.turns { lines.append("**\(t.name(of: turn.speaker))** [\(clock(turn.start))]: \(turn.text)") ; lines.append("") }
            return lines.joined(separator: "\n")
        case .text:
            return t.turns.map { "[\(clock($0.start))] \(t.name(of: $0.speaker)): \($0.text)" }.joined(separator: "\n")
        case .srt:
            return t.segments.enumerated().map { i, s in
                "\(i + 1)\n\(timecode(s.start, ",")) --> \(timecode(s.end, ","))\n\(t.name(of: s.speaker)): \(s.text)\n"
            }.joined(separator: "\n")
        case .vtt:
            return "WEBVTT\n\n" + t.segments.map { s in
                "\(timecode(s.start, ".")) --> \(timecode(s.end, "."))\n<v \(t.name(of: s.speaker))>\(s.text)\n"
            }.joined(separator: "\n")
        case .json:
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            encoder.dateEncodingStrategy = .iso8601
            return String(decoding: try encoder.encode(JSONDocument(t)), as: UTF8.self)
        }
    }

    /// JSON export: the stored fields plus each segment's resolved speaker name.
    struct JSONDocument: Encodable {
        struct Segment: Encodable {
            var speaker: String
            var speakerID: String
            var start: Double
            var end: Double
            var text: String
        }

        var id: UUID
        var title: String
        var startedAt: Date
        var duration: Double
        var app: String?
        var language: String?
        var engine: String
        var summary: String?
        var speakers: [String: String]
        var segments: [Segment]

        init(_ t: CallTranscript) {
            id = t.id
            title = t.displayTitle
            startedAt = t.startedAt
            duration = t.duration
            app = t.app
            language = t.language?.rawValue
            engine = t.engine
            summary = t.summary
            speakers = Dictionary(uniqueKeysWithValues: t.speakers.map { ($0.key, t.name(of: $0)) })
            segments = t.segments.map {
                Segment(speaker: t.name(of: $0.speaker), speakerID: $0.speaker.key, start: $0.start, end: $0.end, text: $0.text)
            }
        }
    }

    public static func clock(_ s: Double) -> String {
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
