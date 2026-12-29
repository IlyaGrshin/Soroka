import SorokaCore
import Testing

struct LanguageSuggestionsTests {
    @Test func systemIdentifiers() {
        let expected: [String: Language?] = [
            "ru-RU": .ru, "de-AT": .de, "pt-BR": .pt, "zh-Hans-CN": .zhHans, "zh-Hant-TW": .zhHant, "zh-HK": .zhHant, "zh": .zhHans,
            "yue-Hant-HK": .yue, "sr-RS": .sr, "sr-Latn-RS": .srLatn, "uz-UZ": .uz, "uz-Cyrl-UZ": .uzCyrl, "no": .nb,
            "nb-NO": .nb, "nn-NO": .nn, "ckb-IQ": .ckb, "ku-TR": .ku, "he-IL": .he, "ca-ES": Language?.none, "": Language?.none,
        ]
        for (identifier, language) in expected { #expect(Language(system: identifier) == language, "\(identifier)") }
    }

    @Test func russianMacWithAnEnglishKeyboard() {
        let s = LanguageSuggestions(preferred: ["ru-RU", "en-RU"], keyboards: ["en", "ru"], region: "RU")
        #expect(s.preselected == [.ru])
        #expect(s.suggested == [.ru, .en])
    }

    @Test func keyboardsAndRegionAddLanguages() {
        let s = LanguageSuggestions(preferred: ["en-US"], keyboards: ["en", "ru", "ka"], region: "KZ")
        #expect(s.preselected == [.en, .ru, .ka])
        #expect(s.suggested == [.en, .ru, .ka, .kk])
    }

    @Test(arguments: [("RU", [Language.en, .ru]), ("KZ", [.en, .ru, .kk]), ("DE", [.en, .de]), ("TW", [.en, .zhHant]), ("IL", [.en, .he])])
    func regions(_ region: String, _ expected: [Language]) {
        #expect(LanguageSuggestions(preferred: ["en-GB"], keyboards: [], region: region).suggested == expected)
    }

    @Test func unsupportedSystemLanguage() {
        #expect(LanguageSuggestions(preferred: ["ca-ES"], keyboards: ["ca"], region: "ES").preselected == [.en])
        #expect(LanguageSuggestions(preferred: ["ca-ES"], keyboards: ["ca"], region: "ES").suggested == [.en, .es])
        #expect(LanguageSuggestions(preferred: [], keyboards: [], region: nil).suggested == [.en])
    }
}
