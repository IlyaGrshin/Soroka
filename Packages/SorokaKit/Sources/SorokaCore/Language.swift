/// Languages the router knows about. Russian is the primary dictation language.
public enum Language: String, Sendable, Codable, CaseIterable, Hashable {
    case ru
    case en

    public var localeIdentifier: String {
        switch self {
        case .ru: "ru_RU"
        case .en: "en_US"
        }
    }
}

/// What a model is used for; routing decisions are made per task.
public enum SpeechTask: String, Sendable, Codable, CaseIterable, Hashable {
    case dictation
    case liveCaptions
    case callTranscription
}

/// Coarse latency requirement used as a routing dimension.
public enum LatencyClass: String, Sendable, Codable, CaseIterable, Hashable {
    /// Push-to-talk: the user is waiting for the text.
    case interactive
    /// Live captions: partial results within ~500 ms.
    case streaming
    /// Post-call processing: throughput matters, latency does not.
    case batch
}
