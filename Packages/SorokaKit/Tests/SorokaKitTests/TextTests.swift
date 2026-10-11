import Testing
@testable import SorokaText

@Suite struct TextTests {
    @Test(arguments: [
        ("Эээ, я думаю, что мм это хорошо.", "Я думаю, что это хорошо."),
        ("Ну, давай созвонимся завтра.", "Давай созвонимся завтра."),
        ("Это, типа, важно.", "Это важно."),
        ("Мы сделали это. Ммм, а потом ушли.", "Мы сделали это. А потом ушли."),
        ("Эмма пришла.", "Эмма пришла."),
        ("Ну и что?", "Ну и что?"),
        ("Я думаю, типа, что это работает.", "Я думаю, что это работает."),
        ("А мы пошли домой.", "А мы пошли домой."),
        ("Ааа, понял.", "Понял."),
    ])
    func russianFillers(input: String, expected: String) {
        #expect(FillerRemover.russian.apply(input) == expected)
    }

    @Test func englishFillers() {
        #expect(FillerRemover.english.apply("Um, I think, uh, we should go.") == "I think, we should go.")
    }

    @Test func insertionFormatting() {
        #expect(InsertionFormatter.format("Привет.", precedingText: nil) == "Привет.")
        #expect(InsertionFormatter.format("Привет.", precedingText: "Сказал:") == " привет.")
        #expect(InsertionFormatter.format("Привет.", precedingText: "Готово. ") == "Привет.")
        #expect(InsertionFormatter.format("API готов.", precedingText: "и") == " API готов.")
        #expect(InsertionFormatter.format("Да.", precedingText: "(") == "да.")
        #expect(InsertionFormatter.format("I went home.", precedingText: "So yesterday,") == " I went home.")
        #expect(InsertionFormatter.format("I'm here.", precedingText: "and") == " I'm here.")
    }

    @Test func replacementMap() {
        let map = ReplacementMap(text: """
            # comment
            ютуб → YouTube
            джира -> Jira
            мерж реквест = merge request
            ёлка → Ёлка
            """)
        #expect(map.apply("Открой ютуб и джиру.") == "Открой YouTube и джиру.")
        #expect(map.apply("Ютуб не грузится") == "YouTube не грузится")
        #expect(map.apply("Создай мерж  реквест в джира.") == "Создай merge request в Jira.")
        #expect(map.apply("Елка стоит") == "Ёлка стоит")
        #expect(map.apply("ютубер") == "ютубер")
        #expect(ReplacementMap(["кафка": "Kafka"]).apply("Кафка упала.") == "Kafka упала.")
        #expect(ReplacementMap([String: String]()).apply("без изменений") == "без изменений")
    }

    @Test func contextTerms() {
        let text = "Привет, Ашот! Вчера Мкртчян отправил отчёт в Сбербанк. Мкртчян ждёт ответа по СБП. Отчёт готов. Meeting в Zoom."
        let terms = ContextTerms.extract(from: text)
        #expect(terms.first == "Мкртчян")
        #expect(terms.contains("Ашот") && terms.contains("Сбербанк") && terms.contains("СБП"))
        #expect(!terms.contains("Привет") && !terms.contains("Вчера") && !terms.contains("Отчёт"))
        #expect(!terms.contains("Zoom"))
    }
}
