import Foundation
import Testing
@testable import SorokaText

@Suite struct CorrectionLearningTests {
    private func pairs(_ inserted: String, _ corrected: String) -> [String] {
        CorrectionDiff.pairs(inserted: inserted, corrected: corrected).map { "\($0.from) → \($0.to)" }
    }

    @Test(arguments: [
        ("Посмотри на ютуб, там всё есть.", "Посмотри на YouTube, там всё есть.", "ютуб → YouTube"),
        ("Это приложение сорока.", "Это приложение Soroka.", "сорока → Soroka"),
        ("Сорока работает.", "Soroka работает.", "Сорока → Soroka"),
        ("Заведи задачу в джира.", "Заведи задачу в Jira.", "джира → Jira"),
        ("Залей на гитхаб.", "Залей на GitHub.", "гитхаб → GitHub"),
        ("Напиши в слак.", "Напиши в Slack.", "слак → Slack"),
        ("Созвон в зум.", "Созвон в Zoom.", "зум → Zoom"),
        ("Пишу на питон.", "Пишу на Python.", "питон → Python"),
        ("Мой новый айфон.", "Мой новый iPhone.", "айфон → iPhone"),
        ("Открой ноушн.", "Открой Notion.", "ноушн → Notion"),
        ("Скинь в вотсап.", "Скинь в WhatsApp.", "вотсап → WhatsApp"),
        ("Это приложение соль ка.", "Это приложение Solka.", "соль ка → Solka"),
        ("Репозиторий в гитлап.", "Репозиторий в Гитлаб.", "гитлап → Гитлаб"),
        ("Позвони Мкртчан завтра.", "Позвони Мкртчян завтра.", "Мкртчан → Мкртчян"),
        ("Счёт в сбербанк.", "Счёт в Сбербанк.", "сбербанк → Сбербанк"),
        ("Открой youtube.", "Открой YouTube.", "youtube → YouTube"),
    ])
    func learnsLookalikes(inserted: String, corrected: String, pair: String) {
        #expect(pairs(inserted, corrected) == [pair])
    }

    @Test(arguments: [
        ("Пришлите отчёт завтра.", "Пришлите отчёт в пятницу."),        // meaning
        ("Пришлите отчёт завтра.", "Пришлите отчёт послезавтра утром."),
        ("Ну, давай созвонимся.", "Давай созвонимся."),                  // filler removal
        ("Давай созвонимся завтра", "Давай созвонимся завтра."),         // punctuation
        ("Давай, созвонимся завтра.", "Давай созвонимся завтра!"),
        ("давай созвонимся.", "Давай созвонимся."),                      // case at a sentence start
        ("Готово. сбербанк ответил.", "Готово. Сбербанк ответил."),
        ("Я пошёл домой.", "Я пошла домой."),                            // grammar (lowercase Cyrillic)
        ("Скажи он придёт.", "Скажи она придёт."),
        ("Привет, Илюха.", "Привет, Илья."),                             // another form of the name
        ("Их было пять.", "Их было 5."),                                 // numbers
        ("Скажи привет.", "Скажи Hello."),                               // Latin, not alike
        ("Это сорока.", "Это сорока, но не та."),                        // insertion
        ("Это СБЕРБАНК.", "Это Сбербанк."),                              // fewer capitals
        ("Запрос на эс кью эль.", "Запрос на SQL."),                      // spelled letters: not supported
        ("раз два три четыре пять", "шесть семь восемь девять десять"),   // rewrite
    ])
    func rejectsOtherEdits(inserted: String, corrected: String) {
        #expect(pairs(inserted, corrected).isEmpty)
    }

    @Test func manyEditsAreARewrite() {
        #expect(pairs("а ютуб б ютуб в ютуб г ютуб", "а YouTube б YouTube в YouTube г YouTube").isEmpty)
        #expect(pairs("а ютуб б ютуб", "а YouTube б YouTube") == ["ютуб → YouTube"]) // once per dictation
    }

    @Test func phoneticKeys() {
        #expect(CorrectionDiff.phoneticKey("ютуб") == CorrectionDiff.phoneticKey("YouTube"))
        #expect(CorrectionDiff.phoneticKey("джира") == CorrectionDiff.phoneticKey("Jira"))
        #expect(CorrectionDiff.phoneticKey("сорока") == "soroka")
        #expect(CorrectionDiff.distance("abc", "abc") == 0)
        #expect(CorrectionDiff.distance("abc", "xyz") == 1)
        #expect(CorrectionDiff.distance("", "") == 0)
    }

    @Test func hunksAndTokens() {
        let h = CorrectionDiff.hunks(["a", "b", "c", "d"], ["a", "x", "c", "d", "e"])
        #expect(h.map { [$0.a.lowerBound, $0.a.upperBound, $0.b.lowerBound, $0.b.upperBound] } == [[1, 2, 1, 2], [4, 4, 4, 5]])
        let t = CorrectionDiff.tokens("Да. — «ютуб», ну")
        #expect(t.map(\.core) == ["Да", "ютуб", "ну"])
        #expect(t.map(\.sentenceStart) == [true, true, false])
    }

    @Test func targetDecidesReplacementOrTerm() {
        let latin = CorrectionPair(from: "ютуб", to: "YouTube")
        #expect(latin.replacement?.to == "YouTube" && latin.term == nil)
        let cyr = CorrectionPair(from: "гитлап", to: "Гитлаб")
        #expect(cyr.replacement?.from == "гитлап" && cyr.term == "Гитлаб")
        let caseOnly = CorrectionPair(from: "сбербанк", to: "Сбербанк")
        #expect(caseOnly.replacement == nil && caseOnly.term == "Сбербанк")
    }

    @Test func addsAfterTwoDictations() {
        var memory = CorrectionMemory()
        let pair = CorrectionPair(from: "ютуб", to: "YouTube")
        let t0 = Date(timeIntervalSince1970: 1_000_000)
        #expect(memory.observe([pair, pair], now: t0).isEmpty) // one count per dictation
        #expect(memory.candidates.first?.count == 1)
        #expect(memory.observe([CorrectionPair(from: "Ютуб", to: "YouTube")], now: t0 + 60).map(\.to) == ["YouTube"])
        #expect(memory.candidates.isEmpty && memory.learned.count == 1)
        #expect(memory.replacements.map(\.to) == ["YouTube"] && memory.terms.isEmpty)
        #expect(memory.observe([pair], now: t0 + 120).isEmpty) // already learned
        #expect(memory.learned.count == 1)
    }

    @Test func knownPairsAreNotCounted() {
        var memory = CorrectionMemory()
        let pair = CorrectionPair(from: "ютуб", to: "YouTube")
        _ = memory.observe([pair], now: .now, known: { _ in true })
        #expect(memory.candidates.isEmpty)
    }

    @Test func unconfirmedPairsExpire() {
        var memory = CorrectionMemory()
        let t0 = Date(timeIntervalSince1970: 1_000_000)
        _ = memory.observe([CorrectionPair(from: "ютуб", to: "YouTube")], now: t0)
        let later = t0 + CorrectionMemory.candidateLifetime + 1
        #expect(memory.observe([CorrectionPair(from: "ютуб", to: "YouTube")], now: later).isEmpty)
        #expect(memory.candidates.first?.count == 1)
    }

    @Test func candidatesAreCapped() {
        var memory = CorrectionMemory()
        let t0 = Date(timeIntervalSince1970: 1_000_000)
        for i in 0..<(CorrectionMemory.maxCandidates + 5) {
            _ = memory.observe([CorrectionPair(from: "слово\(i)", to: "Word\(i)")], now: t0 + Double(i))
        }
        #expect(memory.candidates.count == CorrectionMemory.maxCandidates)
        #expect(!memory.candidates.contains { $0.pair.from == "слово0" })
        #expect(memory.candidates.contains { $0.pair.from == "слово204" })
    }

    @Test func removedPairsAreBlocked() throws {
        var memory = CorrectionMemory()
        let pair = CorrectionPair(from: "ютуб", to: "YouTube")
        _ = memory.observe([pair], now: .now)
        _ = memory.observe([pair], now: .now)
        memory.remove(pair)
        #expect(memory.learned.isEmpty && memory.blocked == [pair])
        _ = memory.observe([pair], now: .now)
        _ = memory.observe([pair], now: .now)
        #expect(memory.learned.isEmpty && memory.candidates.isEmpty)
        let decoded = try JSONDecoder().decode(CorrectionMemory.self, from: JSONEncoder().encode(memory))
        #expect(decoded == memory)
    }

    @Test func readbackToPairs() {
        // The whole path: field before/after insertion, the user's edit, the pairs.
        let before = "Привет. "
        let after = "Привет. Посмотри на ютуб."
        let region = InsertionReadback.insertedRange(before: before, after: after)!
        guard case .corrected(let text) = InsertionReadback.reference(after: after, region: region,
                                                                      later: "Привет. Посмотри на YouTube.") else {
            Issue.record("not corrected")
            return
        }
        #expect(pairs(InsertionReadback.text(after, region), text) == ["ютуб → YouTube"])
    }
}
