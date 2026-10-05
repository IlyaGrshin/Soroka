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
    }
}
