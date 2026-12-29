/// Languages Soroka recognizes. Russian is the primary dictation language; ru and en have their own large models, the
/// others run on TinyASR (`TinyASREngine`, whose codes these raw values are).
public enum Language: String, Sendable, Codable, CaseIterable, Hashable {
    case ru, en
    case uk, de, fr, es, it, pt

    public var localeIdentifier: String {
        switch self {
        case .ru: "ru_RU"
        case .en: "en_US"
        case .uk: "uk_UA"
        case .de: "de_DE"
        case .fr: "fr_FR"
        case .es: "es_ES"
        case .it: "it_IT"
        case .pt: "pt_BR"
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
