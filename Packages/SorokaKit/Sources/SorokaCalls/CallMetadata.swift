import Foundation
import SorokaCore

/// What a calls list shows, without the segments: a few hundred bytes per call, kept in the `CallIndex` database
/// so the list never decodes transcripts (`CallStore.listMetadata(index:)`).
public struct CallMetadata: Sendable, Codable, Hashable, Identifiable {
    public var id: UUID
    public var startedAt: Date
    public var duration: Double
    public var app: String?
    public var language: Language?
    public var engine: String
    public var summary: String?
    public var title: String?
    public var speakerNames: [String: String]
    /// Distinct speakers in order of first appearance.
    public var speakers: [Speaker]
    public var segmentCount: Int

    public init(_ t: CallTranscript) {
        id = t.id
        startedAt = t.startedAt
        duration = t.duration
        app = t.app
        language = t.language
        engine = t.engine
        summary = t.summary
        title = t.title
        speakerNames = t.speakerNames
        speakers = t.speakers
        segmentCount = t.isPlaceholder ? t.listedSegmentCount : t.segments.count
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

    /// A transcript without segments for list UIs typed on `CallTranscript` (`speakers` comes from the metadata,
    /// `isPlaceholder` is true). Load the full transcript with `CallStore.load` when the call is opened.
    public var placeholder: CallTranscript {
        var t = CallTranscript(id: id, startedAt: startedAt, duration: duration, app: app, language: language,
                               engine: engine, segments: [], summary: summary, title: title, speakerNames: speakerNames)
        t.listedSpeakers = speakers
        t.listedSegmentCount = segmentCount
        t.isPlaceholder = true
        return t
    }
}
