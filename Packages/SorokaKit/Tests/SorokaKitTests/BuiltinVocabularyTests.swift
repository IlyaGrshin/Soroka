import Foundation
import Testing
@testable import SorokaText

@Suite struct BuiltinVocabularyTests {
    let map = ReplacementMap(rules: BuiltinVocabulary.rules())

    @Test func inflection() {
        #expect(BuiltinVocabulary.Inflection.feminine.forms(of: "фигма") == ["фигма", "фигмы", "фигме", "фигму", "фигмой"])
        #expect(BuiltinVocabulary.Inflection.feminine.forms(of: "джава") == ["джава", "джавы", "джаве", "джаву", "джавой"])
        #expect(BuiltinVocabulary.Inflection.feminine.forms(of: "кафка").contains("кафки"))
        #expect(BuiltinVocabulary.Inflection.masculine.forms(of: "докер") == ["докер", "докера", "докеру", "докером", "докере"])
        #expect(BuiltinVocabulary.Inflection.masculine.forms(of: "икс код") == ["икс код", "икс кода", "икс коду", "икс кодом", "икс коде"])
        #expect(BuiltinVocabulary.Inflection.none.forms(of: "убунту") == ["убунту"])
    }

    @Test(arguments: [
        ("Открой макет в фигме.", "Открой макет в Figma."),
        ("Заведи тикет в джире и напиши в слак.", "Заведи тикет в Jira и напиши в Slack."),
        ("Я запушил на гитхаб, посмотри на гитхабе.", "Я запушил на GitHub, посмотри на GitHub."),
        ("Сервис крутится в докере под кубернетесом.", "Сервис крутится в Docker под Kubernetes."),
        ("Фигма тормозит.", "Figma тормозит."),
        ("Приложение под айос на свифте.", "Приложение под iOS на Swift."),
        ("Айос обновился.", "iOS обновился."),
        ("Ответ в джейсоне, конфиг в ямле.", "Ответ в JSON, конфиг в YAML."),
        ("Документация к эй пи ай в конфлюенсе.", "Документация к API в Confluence."),
        ("Пишем на джаваскрипте и тайп скрипте.", "Пишем на JavaScript и TypeScript."),
        ("Кэш в редисе, события в кафку.", "Кэш в Redis, события в Kafka."),
        ("Бэкенд на питоне.", "Бэкенд на Python."),
        ("Собрал в икс коде, выложил в тестфлайт.", "Собрал в Xcode, выложил в TestFlight."),
        ("Спроси у чата GPT.", "Спроси у ChatGPT."),
        ("Код на Github, сборка в Gitlab.", "Код на GitHub, сборка в GitLab."),
        ("Установи через NPM.", "Установи через npm."),
        ("Гитхаб-репозиторий обновлён.", "GitHub-репозиторий обновлён."),
    ])
    func replaces(input: String, expected: String) {
        #expect(map.apply(input) == expected)
    }

    /// Ordinary words and names that sound like a product stay as they are.
    @Test(arguments: [
        "Салат из редиса и огурцов.",
        "Редис подорожал.",
        "Я перечитываю Кафку.",
        "Джейсон Стэйтем снялся в боевике.",
        "Мы говорили с Джейсоном.",
        "В террариуме живёт питон.",
        "Питон проглотил кролика.",
        "Главный герой андроид.",
        "Церковь освятила миро.",
        "Я расту, ты растёшь.",
        "Ява и Бали.",
        "Мы пели песню про реакцию.",
        "Скетч на салфетке, фотошоп и канва.",
        "Фигня какая-то.",
        "Сиквел вышел в кино.",
        "Баш на баш.",
        "Гид показал нам город.",
        "Вью гнездо.",
    ])
    func leavesOrdinaryWords(input: String) {
        #expect(map.apply(input) == input)
    }

    /// No form of an entry is a key of another entry (one spelling → one written form).
    @Test func formsAreUnique() {
        var owner: [String: String] = [:]
        for entry in BuiltinVocabulary.entries {
            for form in entry.forms + entry.guardedForms {
                let key = ReplacementMap.key(form)
                #expect(owner[key] == nil || owner[key] == entry.written, "\(form): \(owner[key] ?? "") and \(entry.written)")
                owner[key] = entry.written
            }
        }
        #expect(Set(BuiltinVocabulary.entries.map(\.id)).count == BuiltinVocabulary.entries.count)
    }

    @Test func biasPhrases() {
        let phrases = BuiltinVocabulary.biasPhrases()
        #expect(phrases.contains("деплой") && phrases.contains("фигма") && phrases.contains("гитхаб"))
        // Guarded ordinary words, abbreviations and multi-word spellings are not boosted.
        #expect(!phrases.contains("редисе") && !phrases.contains("эй пи ай") && !phrases.contains("гит хаб"))
        #expect(!phrases.contains { $0.contains(where: \.isUppercase) })
        let off = BuiltinVocabulary.biasPhrases(disabled: ["Figma", "деплой"])
        #expect(!off.contains("фигма") && !off.contains("деплой") && off.contains("гитхаб"))
        #expect(!ReplacementMap(rules: BuiltinVocabulary.rules(disabled: ["Figma"])).apply("в фигме").contains("Figma"))
    }

    /// The user's rules come first and win on the same key.
    @Test func userRulesWin() {
        let rules = [ReplacementMap.Rule(from: "фигма", to: "фигма")] + BuiltinVocabulary.rules()
        #expect(ReplacementMap(rules: rules).apply("Открой фигма и фигме") == "Открой фигма и Figma")
    }

    @Test func afterRule() {
        let map = ReplacementMap(rules: [ReplacementMap.Rule(from: "джейсоне", to: "JSON", after: ["в"])])
        #expect(map.apply("в джейсоне") == "в JSON")
        #expect(map.apply("В джейсоне") == "В JSON")
        #expect(map.apply("о Джейсоне") == "о Джейсоне")
        #expect(map.apply("Джейсоне") == "Джейсоне")
        #expect(map.apply("в, джейсоне") == "в, джейсоне")
    }

    @Test func capitalization() {
        let map = ReplacementMap(["айос": "iOS", "ютуб": "youtube", "мерж реквест": "merge request"])
        #expect(map.apply("Айос вышел") == "iOS вышел")
        #expect(map.apply("Ютуб") == "Youtube")
        #expect(map.apply("Мерж реквест") == "Merge request")
    }

    /// The whole built-in map: built per vocabulary change, applied per segment.
    @Test func speed() {
        let clock = ContinuousClock()
        var built = ReplacementMap([String: String]())
        let build = clock.measure { built = ReplacementMap(rules: BuiltinVocabulary.rules()) }
        let text = "Я запушил ветку на гитхаб, посмотри пул реквест, а потом задеплой на прод и напиши в слак, "
            + "что макет в фигме обновлён, а документация лежит в конфлюенсе рядом с тикетом в джире."
        var out = ""
        let apply = clock.measure { for _ in 0..<100 { out = built.apply(text) } }
        #expect(out.contains("GitHub") && out.contains("Confluence"))
        #expect(build < .milliseconds(200), "build \(build)")
        #expect(apply / 100 < .milliseconds(5), "apply \(apply / 100)")
        print("builtin map: \(BuiltinVocabulary.rules().count) keys, build \(build), apply \(apply / 100) per sentence")
    }
}
