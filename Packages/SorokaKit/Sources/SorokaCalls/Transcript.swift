import Foundation
import SorokaCore

/// Who said it. Mic audio is always the user; app audio is "others", later split by diarization (`remote(n)`).
public enum Speaker: Sendable, Codable, Hashable {
    case me
    case others
    case remote(Int)

    public var label: String {
        switch self {
        case .me: String(localized: "Я", bundle: .module, comment: "Speaker label: the user (microphone)")
        case .others: String(localized: "Собеседники", bundle: .module, comment: "Speaker label: everyone in the call app before speakers are split")
        case .remote(let n): String(localized: "Собеседник \(n + 1)", bundle: .module, comment: "Speaker label: a numbered remote speaker")
        }
    }

    /// Stable key for per-call display names (`CallTranscript.speakerNames`).
    public var key: String {
        switch self {
        case .me: "me"
        case .others: "others"
        case .remote(let n): "remote\(n)"
        }
    }
}

public struct TranscriptSegment: Sendable, Codable, Hashable {
    public var speaker: Speaker
    /// Seconds from the start of the call.
    public var start: Double
    public var end: Double
    public var text: String
    /// Language the segment was recognized in (nil: not decided, older transcripts).
    public var language: Language?

    public init(speaker: Speaker, start: Double, end: Double, text: String, language: Language? = nil) {
        self.speaker = speaker
        self.start = start
        self.end = end
        self.text = text
        self.language = language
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
    /// User-edited title (nil: the app name is shown).
    public var title: String?
    /// User-given speaker names by `Speaker.key`: renaming changes the UI, the search index and exports, not segments.
    public var speakerNames: [String: String]
    /// True for a list copy built from `CallMetadata` (segments not loaded). Not stored.
    public internal(set) var isPlaceholder = false
    /// Placeholder only: speakers and segment count from the metadata. Not stored.
    var listedSpeakers: [Speaker] = []
    var listedSegmentCount = 0

    public init(id: UUID = UUID(), startedAt: Date, duration: Double, app: String?, language: Language?, engine: String,
                segments: [TranscriptSegment], summary: String? = nil, title: String? = nil,
                speakerNames: [String: String] = [:]) {
        self.id = id
        self.startedAt = startedAt
        self.duration = duration
        self.app = app
        self.language = language
        self.engine = engine
        self.segments = segments.sorted { $0.start < $1.start }
        self.summary = summary
        self.title = title
        self.speakerNames = speakerNames
    }

    enum CodingKeys: String, CodingKey {
        case id, startedAt, duration, app, language, engine, segments, summary, title, speakerNames
    }

    /// Files written before `title`/`speakerNames` existed decode with defaults.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        startedAt = try c.decode(Date.self, forKey: .startedAt)
        duration = try c.decode(Double.self, forKey: .duration)
        app = try c.decodeIfPresent(String.self, forKey: .app)
        language = try c.decodeIfPresent(Language.self, forKey: .language)
        engine = try c.decode(String.self, forKey: .engine)
        segments = try c.decode([TranscriptSegment].self, forKey: .segments)
        summary = try c.decodeIfPresent(String.self, forKey: .summary)
        title = try c.decodeIfPresent(String.self, forKey: .title)
        speakerNames = try c.decodeIfPresent([String: String].self, forKey: .speakerNames) ?? [:]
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

    /// Title shown in lists and exports.
    public var displayTitle: String {
        if let title, !title.isEmpty { return title }
        return app ?? String(localized: "Звонок", bundle: .module, comment: "Default call title")
    }

    /// Name shown for a speaker in this call: the user's name if renamed, else the default label.
    public func name(of speaker: Speaker) -> String {
        speakerNames[speaker.key] ?? speaker.label
    }

    /// Longest participant name kept (characters); longer input is cut.
    public static let maxSpeakerNameLength = 60
    /// Longest call title kept (characters): fits a file name (255 bytes) with the date and extension.
    public static let maxTitleLength = 120

    /// Renames a speaker everywhere in this call; nil, blank or the default label resets the name.
    /// Longer names are cut to `maxSpeakerNameLength`.
    public mutating func rename(_ speaker: Speaker, to name: String?) {
        let trimmed = Self.limited(name, to: Self.maxSpeakerNameLength)
        speakerNames[speaker.key] = trimmed.isEmpty || trimmed == speaker.label ? nil : trimmed
    }

    /// Sets the user title: trimmed, cut to `maxTitleLength`; blank clears it.
    public mutating func retitle(_ newTitle: String?) {
        let trimmed = Self.limited(newTitle, to: Self.maxTitleLength)
        title = trimmed.isEmpty ? nil : trimmed
    }

    /// The participant already shown as `name` (case-insensitive), if `speaker` would duplicate them; «Я» is always
    /// taken by the user. Nil when the name is free (or is the speaker's own default label).
    public func speaker(named wanted: String, other renamed: Speaker) -> Speaker? {
        let wanted = Self.limited(wanted, to: Self.maxSpeakerNameLength)
        guard !wanted.isEmpty, wanted != renamed.label else { return nil }
        var candidates = speakers
        if !candidates.contains(.me) { candidates.append(.me) }
        return candidates.first { candidate in
            candidate != renamed
                && name(of: candidate).compare(wanted, options: [.caseInsensitive, .diacriticInsensitive]) == .orderedSame
        }
    }

    private static func limited(_ text: String?, to length: Int) -> String {
        let trimmed = text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return String(trimmed.prefix(length)).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Distinct speakers in order of first appearance.
    public var speakers: [Speaker] {
        if isPlaceholder, segments.isEmpty { return listedSpeakers }
        var seen = Set<Speaker>()
        return segments.compactMap { seen.insert($0.speaker).inserted ? $0.speaker : nil }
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
