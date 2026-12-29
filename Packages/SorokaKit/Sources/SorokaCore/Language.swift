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
