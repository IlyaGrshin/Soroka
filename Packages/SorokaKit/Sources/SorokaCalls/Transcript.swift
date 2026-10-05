import Foundation
import SorokaCore

/// Who said it. Mic audio is always the user; app audio is "others", later split by diarization (`remote(n)`).
public enum Speaker: Sendable, Codable, Hashable {
    case me
    case others
    case remote(Int)

    public var label: String {
        switch self {
        case .me: "Я"
        case .others: "Собеседники"
        case .remote(let n): "Собеседник \(n + 1)"
        }
    }
}

public struct TranscriptSegment: Sendable, Codable, Hashable {
    public var speaker: Speaker
    /// Seconds from the start of the call.
    public var start: Double
    public var end: Double
    public var text: String

    public init(speaker: Speaker, start: Double, end: Double, text: String) {
        self.speaker = speaker
        self.start = start
        self.end = end
        self.text = text
    }
}

/// A finished call: text only (audio is never stored).
public struct CallTranscript: Sendable, Codable, Identifiable {
    public var id: UUID
    public var startedAt: Date
    public var duration: Double
    public var app: String?
    public var language: Language?
    public var engine: String
    public var segments: [TranscriptSegment]
    public var summary: String?

    public init(id: UUID = UUID(), startedAt: Date, duration: Double, app: String?, language: Language?, engine: String,
                segments: [TranscriptSegment], summary: String? = nil) {
        self.id = id
        self.startedAt = startedAt
        self.duration = duration
        self.app = app
        self.language = language
        self.engine = engine
        self.segments = segments.sorted { $0.start < $1.start }
        self.summary = summary
    }

    /// Consecutive segments of the same speaker merged into turns (what the UI and exports show).
    public var turns: [TranscriptSegment] {
        var out: [TranscriptSegment] = []
        for s in segments {
            if var last = out.last, last.speaker == s.speaker, s.start - last.end < 2 {
                last.end = s.end
                last.text += " " + s.text
                out[out.count - 1] = last
            } else {
                out.append(s)
            }
        }
        return out
    }
}

extension CallTranscript {
    /// Splits "others" segments by speaker using diarization of the app channel: each segment gets the
    /// diarized speaker with the largest time overlap (speakers renumbered by first appearance).
    public mutating func applyDiarization(_ turns: [(start: Double, end: Double, speaker: Int)]) {
        var order: [Int: Int] = [:]
        for i in segments.indices where segments[i].speaker == .others {
            let s = segments[i]
            var overlap: [Int: Double] = [:]
            for t in turns {
                let o = min(s.end, t.end) - max(s.start, t.start)
                if o > 0 { overlap[t.speaker, default: 0] += o }
            }
            guard let best = overlap.max(by: { $0.value < $1.value })?.key else { continue }
            let index = order[best] ?? { order[best] = order.count; return order.count - 1 }()
            segments[i].speaker = .remote(index)
        }
    }
}
