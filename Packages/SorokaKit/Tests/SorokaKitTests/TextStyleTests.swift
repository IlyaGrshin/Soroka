import Testing
@testable import SorokaText

@Suite struct TextStyleTests {
    @Test func standardChangesNothing() {
        let text = "Привет, как дела? Всё хорошо."
        #expect(TextStyle.standard.apply(text) == text)
        #expect(InsertionFormatter.format(text, precedingText: "Ок.", style: .standard)
            == InsertionFormatter.format(text, precedingText: "Ок."))
    }

    @Test func punctuationOffKeepsMarksInsideWords() {
        let style = TextStyle(punctuation: false)
        #expect(style.apply("Цена 3.5 рубля, в 10:30, на google.com!") == "Цена 3.5 рубля в 10:30 на google.com")
        #expect(style.apply("Кто-то сказал: «нет» — и ушёл…") == "Кто-то сказал «нет» и ушёл")
        #expect(style.apply("It's 5-7 days, isn't it?") == "It's 5-7 days isn't it")
        #expect(style.apply("Раз.\nДва!") == "Раз\nдва")
        #expect(style.apply("?!").isEmpty)
        #expect(style.apply("На улице -5 градусов, сайт https://soroka.app.") == "На улице -5 градусов сайт https://soroka.app")
        #expect(style.apply("Шанс .5, а не - 5.") == "Шанс .5 а не 5")
    }

    @Test func punctuationOffLowercasesSentencesInsideTheText() {
        let style = TextStyle(punctuation: false, keepCase: ["Маша"])
        #expect(style.apply("Привет. Как дела? Маша пришла. API готов. I think so.")
            == "Привет как дела Маша пришла API готов I think so")
    }

    @Test func capitalsOffLowercasesSentenceStartsOnly() {
        let style = TextStyle(capitalization: false, keepCase: ["Сбер Банк", "YouTube"])
        #expect(style.apply("Привет, Маша. Как дела? Сбер работает. YouTube тоже. ООО «Ромашка».")
            == "привет, Маша. как дела? Сбер работает. YouTube тоже. ООО «Ромашка».")
        #expect(style.apply("«Привет», — сказал он.") == "«привет», — сказал он.")
        #expect(style.apply("Он спросил: «Как дела?» Ответил «нормально».") == "он спросил: «Как дела?» ответил «нормально».")
        // A term written in lowercase is not a name.
        #expect(TextStyle(capitalization: false, keepCase: ["деплой"]).apply("Деплой готов.") == "деплой готов.")
    }

    @Test func formatterAppliesStyleBeforeSpacing() {
        let off = TextStyle(punctuation: false, capitalization: false)
        #expect(InsertionFormatter.format("Привет.", precedingText: "Готово.", style: off) == " привет")
        #expect(InsertionFormatter.format("...", precedingText: "Готово", style: off).isEmpty)
        #expect(InsertionFormatter.format("Привет.", precedingText: nil, style: off) == "привет")
        // Capitals on, punctuation off: the start follows the field, as with punctuation.
        let noMarks = TextStyle(punctuation: false)
        #expect(InsertionFormatter.format("Привет. Как дела?", precedingText: "", style: noMarks) == "Привет как дела")
        #expect(InsertionFormatter.format("Привет.", precedingText: "ну", style: noMarks) == " привет")
    }

    @Test func vocabularyWordsKeepTheirCaseAfterACommaToo() {
        let style = TextStyle(keepCase: ["Маша"])
        #expect(InsertionFormatter.format("Маша пришла.", precedingText: "Смотри,", style: style) == " Маша пришла.")
        #expect(InsertionFormatter.format("Она пришла.", precedingText: "Смотри,", style: style) == " она пришла.")
    }
}
