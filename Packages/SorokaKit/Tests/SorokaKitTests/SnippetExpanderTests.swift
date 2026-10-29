import Testing
@testable import SorokaText

@Suite struct SnippetExpanderTests {
    let snippets = SnippetExpander([
        .init(phrase: "мой имейл", text: "ivan@example.com"),
        .init(phrase: "моя подпись", text: "С уважением,\nИван Петров\n"),
        .init(phrase: "ссылка на календарь", text: "https://cal.com/ivan?a=b"),
    ])

    @Test func phraseInsideASentenceKeepsThePunctuationAround() {
        #expect(snippets.apply("Пишите на мой имейл, отвечу.") == "Пишите на ivan@example.com, отвечу.")
        #expect(snippets.apply("Пишите на мой имейл.") == "Пишите на ivan@example.com.")
    }

    @Test func phraseSaidAloneLosesTheRecognizersPeriod() {
        #expect(snippets.apply("Мой имейл.") == "ivan@example.com")
        #expect(snippets.apply(" Моя подпись.") == " С уважением,\nИван Петров") // the text's own end, trimmed
        #expect(snippets.apply("Спасибо. Моя подпись!") == "Спасибо. С уважением,\nИван Петров")
        // Followed by more text: the sentence keeps its end.
        #expect(snippets.apply("Мой имейл. Пишите.") == "ivan@example.com. Пишите.")
    }

    @Test func caseYoAndCommasDoNotMatter() {
        #expect(snippets.apply("МОЙ ИМЕЙЛ") == "ivan@example.com")
        #expect(snippets.apply("Ссылка, на календарь.") == "https://cal.com/ivan?a=b")
    }

    @Test func anyCaseFormOfThePhrase() {
        let expander = SnippetExpander([
            .init(phrase: "моя почта", text: "ivan@example.com"),
            .init(phrase: "мой адрес", text: "Москва, Тверская, 1"),
            .init(phrase: "наша переговорка", text: "Переговорка «Сорока», 3 этаж"),
            .init(phrase: "рабочий телефон", text: "+7 900 000-00-00"),
        ])
        #expect(expander.apply("Пришлите на мою почту.") == "Пришлите на ivan@example.com.")
        #expect(expander.apply("Нет моей почты") == "Нет ivan@example.com")
        #expect(expander.apply("доставка по моему адресу") == "доставка по Москва, Тверская, 1")
        #expect(expander.apply("встречаемся в нашей переговорке") == "встречаемся в Переговорка «Сорока», 3 этаж")
        #expect(expander.apply("звоните на рабочий телефон") == "звоните на +7 900 000-00-00")
        #expect(expander.apply("по рабочему телефону") == "по +7 900 000-00-00")
        #expect(snippets.apply("под моей подписью") == "под С уважением,\nИван Петров")
        #expect(snippets.apply("пришлите ссылку на календарь") == "пришлите https://cal.com/ivan?a=b")
        #expect(snippets.apply("в моём имейле") == "в ivan@example.com")
    }

    @Test func otherWordsDoNotMatch() {
        #expect(snippets.apply("мост имейл") == "мост имейл")
        #expect(snippets.apply("подписать договор") == "подписать договор")
    }

    @Test func liveInsertionWaitsOnTheStartOfAnyForm() {
        #expect(snippets.startsPhrase(["Пришлите", "на", "мою"])) // «мою подпись»
        #expect(snippets.startsPhrase(["Пишите", "на", "мой"]))
        #expect(snippets.startsPhrase(["под", "моей"]))
        #expect(snippets.startsPhrase(["пришлите", "ссылку", "на"]))
        #expect(!snippets.startsPhrase(["пришлите", "ссылку", "на", "сайт"]))
        #expect(!snippets.startsPhrase(["Пишите"]))
    }

    @Test func wholeWordsOnly() {
        #expect(snippets.apply("мой имейлик") == "мой имейлик")
        #expect(snippets.apply("достой имейл") == "достой имейл")
    }

    @Test func theReplacedFormOfThePhraseMatchesToo() {
        let map = ReplacementMap(["имейл": "email"])
        let expander = SnippetExpander([.init(phrase: "мой имейл", text: "ivan@example.com")], replacements: map.apply)
        #expect(expander.apply(map.apply("Пишите на мой имейл")) == "Пишите на ivan@example.com")
    }

    @Test func emptyPhrasesOrTextsAreSkipped() {
        let expander = SnippetExpander([.init(phrase: " ", text: "x"), .init(phrase: "пусто", text: "  \n")])
        #expect(expander.isEmpty)
        #expect(expander.phrases.isEmpty)
    }
}
