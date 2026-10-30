import Testing
@testable import SorokaText

@Suite struct VoiceCommandsTests {
    let ru = VoiceCommands.russian

    func apply(_ text: String, preceding: String? = nil, capitalize: Bool = true) -> String {
        ru.apply(text, preceding: preceding, capitalize: capitalize)
    }

    @Test func lineBreaksEatTheRecognizersPunctuation() {
        #expect(apply("Привет, новая строка, как дела?") == "Привет\nКак дела?")
        #expect(apply("Привет. Новая строка. Как дела?") == "Привет.\nКак дела?")
        #expect(apply("Первое. Новый абзац. Второе.") == "Первое.\n\nВторое.")
        #expect(apply("Пишите с новой строки, адрес") == "Пишите\nАдрес")
        #expect(apply("Первое, с красной строки второе") == "Первое\n\nВторое")
    }

    @Test func noCapitalWithoutCapitals() {
        #expect(apply("привет новая строка как дела", capitalize: false) == "привет\nкак дела")
    }

    @Test func listItems() {
        #expect(apply("Новый пункт молоко, новый пункт хлеб.") == "• Молоко\n• Хлеб.")
        #expect(apply(" Новый пункт молоко", preceding: "Купить:") == "\n• Молоко")
        #expect(apply(" Следующий пункт хлеб", preceding: "• Молоко\n") == "• Хлеб")
    }

    @Test func quotesAndBracketsHugTheText() {
        // The comma after the closing quote is the recognizer's and may be right; the one before the opening goes.
        #expect(apply("Он сказал, открой кавычки, привет, закрой кавычки, и ушёл.") == "Он сказал «привет», и ушёл.")
        #expect(apply("Встреча открыть скобку завтра закрыть скобку в десять") == "Встреча (завтра) в десять")
        #expect(apply("Кавычки открываются ура кавычки закрываются") == "«ура»")
    }

    @Test func oneWordPunctuationNamesStayWords() {
        #expect(apply("Поставь точку и тире.") == "Поставь точку и тире.")
        #expect(apply("Новая машина и новый дом.") == "Новая машина и новый дом.")
    }

    @Test func liveInsertionWaitsOnACommandsStart() {
        #expect(ru.startsPhrase(["купить", "молоко,", "новая"]))
        #expect(ru.startsPhrase(["он", "сказал", "открой"]))
        #expect(!ru.startsPhrase(["купить", "молоко"]))
    }

    @Test func english() {
        #expect(VoiceCommands.english.apply("Hi, new line, how are you?", preceding: nil, capitalize: true) == "Hi\nHow are you?")
        #expect(VoiceCommands.english.apply("She said open quote hello close quote", preceding: nil, capitalize: true)
            == "She said “hello”")
    }
}
