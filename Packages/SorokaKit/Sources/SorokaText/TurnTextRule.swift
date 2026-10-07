import Foundation

/// What the end of a recognizer hypothesis says about the phrase: finished, certainly unfinished, or no clue.
public enum TurnTextCue: String, Sendable, Codable {
    case complete
    case incomplete
    case neutral
}

/// Zero-model end-of-phrase cue from the text of a hypothesis (GigaAM e2e emits punctuation and casing):
/// a hypothesis ending with `. ? !` is a finished phrase; one ending with a comma, a dash, a colon or a word that
/// cannot end a Russian phrase (conjunction, preposition, particle, hesitation) is unfinished. Measured in
/// `Tools/convert/smart_turn/RESULTS.md` («Text cue»). Russian only: other languages get `neutral`.
public enum TurnTextRule {
    public static func cue(_ text: String, russian: Bool = true) -> TurnTextCue {
        guard russian else { return .neutral }
        var trimmed = Substring(text)
        while let last = trimmed.last, last.isWhitespace || "»\"')]".contains(last) { trimmed = trimmed.dropLast() }
        guard let last = trimmed.last else { return .neutral }
        if ",;:-–—".contains(last) { return .incomplete }
        let word = trimmed.split(whereSeparator: { $0.isWhitespace }).last.map {
            $0.lowercased().replacingOccurrences(of: "ё", with: "е").filter { $0.isLetter || $0 == "-" }
        } ?? ""
        // «Ну вот.»: the model adds a period to a hesitation; «Что?» is a whole question.
        if danglingWords.contains(word), !"?!".contains(last) { return .incomplete }
        if last == "…" || trimmed.hasSuffix("..") { return .neutral }
        if ".?!".contains(last) { return .complete }
        return .neutral
    }

    /// Words a Russian phrase does not end with: conjunctions, prepositions, particles, hesitations.
    public static let danglingWords: Set<String> = [
        // conjunctions
        "и", "а", "но", "или", "либо", "да", "что", "чтобы", "если", "когда", "потому", "поэтому", "так", "как", "хотя",
        "пока", "чем", "зато", "однако", "причем", "притом", "ибо", "раз", "словно", "будто", "тоже", "также",
        "который", "которая", "которое", "которые", "которых", "которым", "которого", "где", "куда", "откуда",
        // prepositions
        "в", "во", "на", "с", "со", "к", "ко", "по", "для", "о", "об", "обо", "у", "от", "до", "за", "из", "изо",
        "без", "под", "над", "при", "про", "через", "между", "перед", "около", "после", "вокруг", "среди", "из-за",
        "из-под", "насчет", "вместо", "кроме", "против", "ради", "сквозь",
        // particles
        "не", "ни", "же", "ли", "бы", "ведь", "вот", "даже", "лишь", "только",
        // hesitations
        "ну", "э", "ээ", "эээ", "м", "мм", "ммм", "эм", "типа", "короче", "это", "значит", "вообще",
    ]
}
