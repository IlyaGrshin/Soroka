/// Languages Soroka recognizes. Russian is the primary dictation language; ru and en have their own large models, the
/// others run on TinyASR (`TinyASREngine`). Raw values are locale identifiers (names, flags and system settings are
/// looked up by them); a language TinyASR writes in two scripts is two cases.
public enum Language: String, Sendable, Codable, CaseIterable, Hashable {
    case ru, en
    case uk, de, fr, es, it, pt
    case af, am, ar, `as`, az, ba, be, bg, bn, bs, ckb, cs, da, el, et, fa, fi, gu, he, hi, hr, hu, hy, id, `is`, ja
    case ka, kk, km, kn, ko, ku, ky, lo, lt, lv, mk, ml, mn, mr, ms, my, nb, nl, nn, or, pa, pl, ro, si, sk, sl, sq
    case sr, srLatn = "sr-Latn", sv, ta, te, tg, th, tk, tr, tt, ur, uz, uzCyrl = "uz-Cyrl", vi, yue
    case zhHans = "zh-Hans", zhHant = "zh-Hant"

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
        default: rawValue
        }
    }

    /// Recognized noticeably worse than the others: a word error rate of 15% and more on 100 FLEURS phrases, or, without
    /// spaces between words, a character error rate of 10% and more. No recordings for Kurmanji: by its authors' numbers.
    public var isLessAccurate: Bool { Self.lessAccurate.contains(self) }

    private static let lessAccurate: Set<Self> = [
        .af, .am, .as, .ckb, .gu, .he, .kn, .ku, .lo, .ml, .mr, .or, .pa, .ta, .te, .th, .yue,
    ]

    /// The language's code in TinyASR's models, where it isn't the raw value.
    public var tinyASRCode: String {
        switch self {
        case .srLatn: "sr_latn"
        case .ku: "ku-Kurmanji"
        case .ckb: "ku-Sorani"
        case .nb: "no-Bokmål"
        case .nn: "no-Nynorsk"
        case .zhHans: "zh-Hans"
        case .zhHant: "zh-Hant"
        case .uz: "uz-Latn"
        default: rawValue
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
