import Foundation
import Testing
@testable import SorokaText

/// Finding the dictated region again after the field changed around it (`InsertionReadback.locate`), and keeping
/// the pairs it yields.
@Suite struct InsertionReadbackTests {
    private func anchored(before: String, after: String) -> InsertionReadback.Anchored {
        InsertionReadback.Anchored(after: after, region: InsertionReadback.insertedRange(before: before, after: after)!)
    }

    @Test func unchangedAndCorrectedInPlace() {
        let a = anchored(before: "Привет. ", after: "Привет. Посмотри на ютуб.")
        #expect(a.dictated == "Посмотри на ютуб." && a.left == "Привет. " && a.right.isEmpty)
        #expect(InsertionReadback.locate(a, in: "Привет. Посмотри на ютуб.") == .unchanged("Посмотри на ютуб."))
        #expect(InsertionReadback.locate(a, in: "Привет. Посмотри на YouTube.") == .corrected("Посмотри на YouTube."))
    }

    @Test func textAppendedAfterTheCorrection() {
        let a = anchored(before: "Коллеги, привет. ", after: "Коллеги, привет. Отправь в гитлаб")
        // The user fixed the last word and typed on: the appended words are not part of the region.
        #expect(InsertionReadback.locate(a, in: "Коллеги, привет. Отправь в GitLab, пожалуйста. Спасибо!")
                == .corrected("Отправь в GitLab,"))
        #expect(InsertionReadback.locate(a, in: "Коллеги, привет. Отправь в гитлаб и проверь сборку")
                == .unchanged("Отправь в гитлаб"))
        // Typed on in the middle of a document: the right context moved but is still there.
        let b = anchored(before: "Первый абзац текста. \n\nВторой абзац, длинный и разный.",
                         after: "Первый абзац текста. Залей на гитхаб.\n\nВторой абзац, длинный и разный.")
        #expect(b.dictated == "Залей на гитхаб.")
        #expect(InsertionReadback.locate(b, in: "Первый абзац текста. Залей на GitHub. И ещё.\n\nВторой абзац, длинный и разный.")
                == .corrected("Залей на GitHub. И ещё."))
    }

    @Test func terminalPromptAndOutput() {
        let prompt = "Last login: Fri Oct  9 10:00:00 on ttys001\nuser@mac ~ % "
        let a = anchored(before: prompt, after: prompt + "git push origin mane")
        let later = prompt + "git push origin main\nEverything up-to-date\nuser@mac ~ % "
        #expect(InsertionReadback.locate(a, in: later) == .corrected("git push origin main"))
        // Output only (the user ran it as dictated).
        #expect(InsertionReadback.locate(a, in: prompt + "git push origin mane\nerror: src refspec mane\nuser@mac ~ % ")
                == .unchanged("git push origin mane"))
    }

    @Test func editBeforeTheRegion() {
        let before = "Здравствуйте, Анна Сергеевна и коллеги из отдела продаж. "
        let after = before + "Пришлите отчёт в пятницу. С уважением, Илья."
        let a = InsertionReadback.Anchored(after: after,
                                           region: before.utf16.count..<(before + "Пришлите отчёт в пятницу.").utf16.count)
        #expect(a.right == " С уважением, Илья.")
        let later = "Добрый день, Анна Сергеевна и коллеги из отдела продаж. Пришлите отчёт в среду. С уважением, Илья."
        #expect(InsertionReadback.locate(a, in: later) == .corrected("Пришлите отчёт в среду."))
    }

    @Test func regionMovedByScrollback() {
        let history = (0..<200).map { "line \($0) of earlier output" }.joined(separator: "\n") + "\n% "
        let a = anchored(before: history, after: history + "brew install ffmpag")
        // The terminal dropped the oldest lines and printed more after the command.
        let trimmed = history.split(separator: "\n", omittingEmptySubsequences: false).dropFirst(120).joined(separator: "\n")
        let later = trimmed + "brew install ffmpeg\n==> Downloading ffmpeg\n==> Pouring ffmpeg\n% "
        #expect(InsertionReadback.locate(a, in: later) == .corrected("brew install ffmpeg"))
        // Only the tail around the caret was read.
        #expect(InsertionReadback.locate(a, in: String(later.suffix(300))) == .corrected("brew install ffmpeg"))
    }

    @Test func givesUpWhenAmbiguousOrGone() {
        let left = "Ответ на ваш вопрос: "
        let a = anchored(before: left, after: left + "нет.")
        #expect(InsertionReadback.locate(a, in: left + "да. " + left + "нет.") == .unknown)
        #expect(InsertionReadback.locate(a, in: "") == .unknown) // the message was sent, the field cleared
        #expect(InsertionReadback.locate(a, in: "Совсем другой текст.") == .unknown)
        // The same text twice reads the same: not ambiguous.
        #expect(InsertionReadback.locate(a, in: left + "нет. " + left + "нет.") == .unchanged("нет."))
    }

    @Test func regionAtFieldStart() {
        let a = anchored(before: "", after: "Позвони Мкртчан завтра.")
        #expect(a.left.isEmpty)
        #expect(InsertionReadback.locate(a, in: "Позвони Мкртчян завтра. И ещё одно.") == .corrected("Позвони Мкртчян завтра."))
    }

    @Test func pendingCandidatePersists() throws {
        let suite = "soroka-tests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let key = "vocabularyLearned"
        var memory = CorrectionMemory.load(from: defaults, key: key)
        let pair = CorrectionPair(from: "ютуб", to: "YouTube")
        #expect(memory.observe([pair], now: .now).isEmpty)
        memory.save(to: defaults, key: key)
        #expect(defaults.data(forKey: key) != nil)
        var reloaded = CorrectionMemory.load(from: defaults, key: key)
        #expect(reloaded.count(of: pair) == 1)
        #expect(reloaded.observe([pair], now: .now) == [pair])
        #expect(reloaded.learned.map(\.pair) == [pair] && reloaded.count(of: pair) == nil)
    }
}
