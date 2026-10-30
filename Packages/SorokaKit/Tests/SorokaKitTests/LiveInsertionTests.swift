import Testing
@testable import SorokaText

/// A text field with the caret at the end, driven by `LiveInsertionCursor` the way the app drives the real one.
private struct Harness {
    var cursor: LiveInsertionCursor
    var field: String
    /// The field can replace text before the caret (Accessibility); else corrections fall back.
    var canReplace = true
    var calls = 0
    var corrected = 0
    /// Every state the field went through (to check nothing was inserted and deleted again).
    var history: [String] = []
    let fillers: @Sendable (String) -> String
    let replacements: ReplacementMap
    let style: TextStyle
    let snippets: SnippetExpander
    let commands: VoiceCommands

    init(policy: LiveInsertionPolicy = .fine, prefix: String = "", discourse: Bool = false,
         replacements: ReplacementMap = ReplacementMap([String: String]()), style: TextStyle = .standard,
         commands: VoiceCommands = .none, snippets: SnippetExpander = .none) {
        let fillers: @Sendable (String) -> String = { FillerRemover.russian.apply($0, removeDiscourseFillers: discourse) }
        self.fillers = fillers
        self.replacements = replacements
        self.style = style
        self.snippets = snippets
        self.commands = commands
        cursor = LiveInsertionCursor(policy: policy, fillers: fillers, replacements: { replacements.apply($0) },
                                     replacementKeys: replacements.entries.map(\.from),
                                     fillerPhrases: discourse ? FillerRemover.russian.discourseFillers : [], style: style,
                                     commands: commands, snippets: snippets)
        field = prefix
        history = [prefix]
    }

    mutating func insert(_ text: String) {
        field += text
        calls += 1
        history.append(field)
    }

    /// A streaming hypothesis; `agreed` defaults to all words.
    /// `confidence`/`rightContext`: per-word evidence (`LiveInsertionPolicy.confidentWords`).
    mutating func partial(_ segment: Int, _ text: String, agreed: Int? = nil, confidence: [Float] = [],
                          rightContext: [Double] = [], at t: Double = 0) {
        let words = text.split(separator: " ").map(String.init)
        let field = field
        if let chunk = cursor.partial(segment: segment, words: words, agreed: agreed ?? words.count,
                                      evidence: WordEvidence(confidence: confidence, rightContext: rightContext), now: t,
                                      preceding: { String(field.suffix(64)) }) {
            insert(chunk)
        }
    }

    /// The segment's raw final text (the pipeline delivers `fillers(raw)`).
    mutating func final(_ segment: Int, _ raw: String, at t: Double = 0) {
        let field = field
        perform(cursor.final(segment: segment, text: fillers(raw), preceding: { String(field.suffix(64)) }))
        let now = self.field
        if let chunk = cursor.resume(now: t, preceding: { String(now.suffix(64)) }) { insert(chunk) }
    }

    mutating func finish() { perform(cursor.finish()) }

    mutating func perform(_ steps: [LiveInsertionStep]) {
        for step in steps {
            switch step {
            case .insert(let text): insert(text)
            case let .correct(inserted, final, fallback):
                if canReplace, field.hasSuffix(inserted) {
                    field = String(field.dropLast(inserted.count)) + final
                    calls += 1
                    corrected += 1
                    history.append(field)
                } else if !fallback.isEmpty {
                    insert(fallback)
                }
            }
        }
    }

    /// Today's segment-wise insertion of the same final segments.
    func reference(_ raws: [String], prefix: String = "") -> String {
        var text = prefix
        for raw in raws {
            let segment = fillers(raw)
            guard !segment.isEmpty else { continue }
            let preceding = String(text.suffix(64))
            let formatted = InsertionFormatter.format(replacements.apply(segment), precedingText: preceding, style: style)
            text += snippets.apply(commands.apply(formatted, preceding: preceding, capitalize: style.capitalization))
        }
        return text
    }
}

@Suite struct LiveInsertionTests {
    @Test func stableWordsGoInWhileSpeakingAndTheRestAtCommit() {
        var h = Harness()
        h.partial(0, "Давай")
        #expect(h.field.isEmpty) // one hypothesis: nothing agreed yet
        h.partial(0, "Давай созвонимся")
        h.partial(0, "Давай созвонимся завтра")
        #expect(h.field == "Давай")
        h.partial(0, "Давай созвонимся завтра в десять")
        // Agreed with the previous hypothesis: 3 words; holdBack 1 keeps "завтра" until the next one is stable.
        #expect(h.field == "Давай созвонимся")
        h.final(0, "Давай созвонимся завтра в десять утра.")
        #expect(h.field == h.reference(["Давай созвонимся завтра в десять утра."]))
        #expect(h.cursor.divergences == 0)
        #expect(h.calls == 3)
    }

    @Test func hesitationsAreFilteredBeforeInsertion() {
        var h = Harness()
        for text in ["Эээ", "Эээ я", "Эээ я думаю", "Эээ я думаю мм", "Эээ я думаю мм что", "Эээ я думаю мм что это"] {
            h.partial(0, text)
        }
        h.final(0, "Эээ я думаю мм что это хорошо.")
        #expect(h.field == h.reference(["Эээ я думаю мм что это хорошо."]))
        #expect(h.field == "Я думаю что это хорошо.")
        for state in h.history { #expect(!state.lowercased().contains("эээ") && !state.contains(" мм")) }
        #expect(h.cursor.divergences == 0)
    }

    @Test func discourseFillerAtChunkBoundaryIsHeldBack() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0, punctuationHold: 0), discourse: true)
        h.partial(0, "Тест, типа,")
        h.partial(0, "Тест, типа,")
        // "типа" is the last word: whether it goes depends on what follows.
        #expect(h.field == "Тест")
        h.partial(0, "Тест, типа, важный")
        h.partial(0, "Тест, типа, важный")
        h.final(0, "Тест, типа, важный.")
        #expect(h.field == h.reference(["Тест, типа, важный."]))
        #expect(h.field == "Тест важный.")
        for state in h.history { #expect(!state.contains("типа")) }
    }

    @Test func multiWordReplacementAtChunkBoundaryIsHeldBack() {
        let map = ReplacementMap(text: "мерж реквест → merge request\nютуб → YouTube")
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0), replacements: map)
        h.partial(0, "Создай мерж")
        h.partial(0, "Создай мерж")
        #expect(h.field == "Создай") // "мерж" may start "мерж реквест"
        h.partial(0, "Создай мерж реквест на ютуб")
        h.partial(0, "Создай мерж реквест на ютуб")
        #expect(h.field == "Создай merge request на YouTube")
        h.final(0, "Создай мерж реквест на ютуб.")
        #expect(h.field == h.reference(["Создай мерж реквест на ютуб."]))
        for state in h.history { #expect(!state.contains("мерж")) }
    }

    @Test func snippetPhraseIsHeldBackAndExpandedWhileSpeaking() {
        let snippets = SnippetExpander([.init(phrase: "мой имейл", text: "ivan@example.com")])
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0), snippets: snippets)
        h.partial(0, "Пишите на мой")
        h.partial(0, "Пишите на мой")
        #expect(h.field == "Пишите на") // "мой" may start the snippet
        h.partial(0, "Пишите на мой имейл, отвечу")
        h.partial(0, "Пишите на мой имейл, отвечу")
        #expect(h.field.hasPrefix("Пишите на ivan@example.com"))
        h.final(0, "Пишите на мой имейл, отвечу.")
        #expect(h.field == "Пишите на ivan@example.com, отвечу.")
        #expect(h.field == h.reference(["Пишите на мой имейл, отвечу."]))
        for state in h.history { #expect(!state.contains("мой")) }
    }

    @Test func inflectedSnippetPhraseIsHeldBackToo() {
        let snippets = SnippetExpander([.init(phrase: "моя почта", text: "ivan@example.com")])
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0), snippets: snippets)
        h.partial(0, "Пришлите на мою")
        h.partial(0, "Пришлите на мою")
        #expect(h.field == "Пришлите на")
        h.final(0, "Пришлите на мою почту.")
        #expect(h.field == "Пришлите на ivan@example.com.")
        for state in h.history { #expect(!state.contains("мою")) }
    }

    @Test func voiceCommandIsHeldBackAndCarriedOutWhileSpeaking() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0), commands: .russian)
        h.partial(0, "Купить молоко, новая")
        h.partial(0, "Купить молоко, новая")
        #expect(h.field == "Купить молоко") // «новая» may start «новая строка»
        h.partial(0, "Купить молоко, новая строка, хлеб")
        h.partial(0, "Купить молоко, новая строка, хлеб")
        h.final(0, "Купить молоко, новая строка, хлеб.")
        #expect(h.field == "Купить молоко\nХлеб.")
        #expect(h.field == h.reference(["Купить молоко, новая строка, хлеб."]))
        for state in h.history { #expect(!state.contains("новая")) }
    }

    @Test func snippetTextIsNotStyled() {
        let snippets = SnippetExpander([.init(phrase: "моя подпись", text: "С уважением,\nИван Петров")])
        var h = Harness(prefix: "Спасибо! ", style: TextStyle(punctuation: false, capitalization: false), snippets: snippets)
        h.final(0, "Моя подпись.")
        #expect(h.field == "Спасибо! С уважением,\nИван Петров")
    }

    @Test func capitalizationAndSpacingAcrossSegments() {
        var h = Harness(prefix: "Он сказал:")
        h.partial(0, "Привет как")
        h.partial(0, "Привет как дела")
        #expect(h.field == "Он сказал: привет")
        // The next segment's partial arrived before the previous one's final text: inserted right after it.
        h.partial(1, "Давай завтра")
        h.partial(1, "Давай завтра созвонимся")
        #expect(h.field == "Он сказал: привет")
        h.final(0, "Привет, как дела?")
        #expect(h.field == "Он сказал: привет, как дела? Давай")
        h.partial(1, "Давай завтра созвонимся утром")
        #expect(h.field == "Он сказал: привет, как дела? Давай завтра")
        h.final(1, "Давай завтра созвонимся утром.")
        #expect(h.field == h.reference(["Привет, как дела?", "Давай завтра созвонимся утром."], prefix: "Он сказал:"))
        #expect(h.cursor.divergences == 0)
    }

    @Test func pendingPartialOfNextSegmentIsInsertedAfterTheCommit() {
        var h = Harness()
        h.partial(0, "Раз два три")
        h.partial(0, "Раз два три")
        h.partial(1, "Четыре пять шесть")
        h.partial(1, "Четыре пять шесть")
        #expect(h.field == "Раз два")
        h.final(0, "Раз два три.")
        #expect(h.field == "Раз два три. Четыре пять")
        h.final(1, "Четыре пять шесть.")
        #expect(h.field == h.reference(["Раз два три.", "Четыре пять шесть."]))
    }

    @Test func changedStableWordIsCorrectedInPlace() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0))
        h.partial(0, "Данных пока нет")
        h.partial(0, "Данных пока нет")
        #expect(h.field == "Данных пока нет")
        h.final(0, "Данных пока не хватает.")
        #expect(h.cursor.divergences == 1)
        #expect(h.corrected == 1)
        #expect(h.field == h.reference(["Данных пока не хватает."]))
    }

    @Test func changedStableWordWithoutReplacementFallsBackToTheRemainingWords() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0))
        h.canReplace = false
        h.partial(0, "Данных пока нет")
        h.partial(0, "Данных пока нет")
        h.final(0, "Данных пока не хватает.")
        #expect(h.cursor.divergences == 1)
        #expect(h.field == "Данных пока нет хватает.")
    }

    @Test func prefixOfAMergedWordStillMatches() {
        // "И того" → "Итого": the inserted "И" is still a prefix of the final text.
        var h = Harness()
        h.partial(0, "И того три")
        h.partial(0, "И того три")
        #expect(h.field == "И того")
        h.final(0, "Итого три задачи.")
        #expect(h.cursor.divergences == 1)
        #expect(h.field == "Итого три задачи.")
        var g = Harness()
        g.partial(0, "И того")
        g.partial(0, "И того")
        #expect(g.field == "И")
        g.final(0, "Итого три задачи.")
        #expect(g.cursor.divergences == 0)
        #expect(g.field == "Итого три задачи.")
    }

    @Test func punctuationWaitsForStableWordsAfterIt() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0, punctuationHold: 2))
        h.partial(0, "Два часа, и")
        h.partial(0, "Два часа, и")
        #expect(h.field == "Два часа") // one stable word after the comma: it waits
        h.partial(0, "Два часа и в итоге")
        h.partial(0, "Два часа и в итоге")
        #expect(h.field == "Два часа и в итоге")
        h.final(0, "Два часа и в итоге решили.")
        #expect(h.cursor.divergences == 0)
        #expect(h.field == h.reference(["Два часа и в итоге решили."]))
    }

    @Test func unagreedOrInexactWordsWait() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0, punctuationHold: 0))
        h.partial(0, "Один два три", agreed: 0)
        h.partial(0, "Один два три", agreed: 1)
        #expect(h.field == "Один")
        // LocalAgreement ignores case and punctuation; insertion needs the exact same spelling twice.
        h.partial(0, "Один два, три", agreed: 3)
        #expect(h.field == "Один")
    }

    @Test func coarsePacingBatchesChunks() {
        var h = Harness(policy: LiveInsertionPolicy(minWords: 3, minInterval: 1.0, holdBack: 0, punctuationHold: 0))
        h.partial(0, "Раз два", at: 0.0)
        h.partial(0, "Раз два три", at: 0.3)
        #expect(h.field.isEmpty) // 2 agreed words, not due yet
        h.partial(0, "Раз два три", at: 0.6)
        #expect(h.field == "Раз два три")
        h.partial(0, "Раз два три четыре", at: 0.9)
        h.partial(0, "Раз два три четыре", at: 1.2)
        #expect(h.field == "Раз два три") // 1 word, 0.6 s since the last chunk
        h.partial(0, "Раз два три четыре", at: 1.7)
        #expect(h.field == "Раз два три четыре")
        h.final(0, "Раз два три четыре пять.")
        #expect(h.calls == 3)
        #expect(h.field == h.reference(["Раз два три четыре пять."]))
    }

    @Test func offPolicyIsSegmentWise() {
        var h = Harness(policy: .off, prefix: "Итак,")
        h.partial(0, "Мы начали")
        h.partial(0, "Мы начали работу")
        #expect(h.field == "Итак,")
        h.final(0, "Мы начали работу.")
        h.final(1, "Эээ.")
        h.final(2, "Всё хорошо.")
        #expect(h.calls == 2)
        #expect(h.field == h.reference(["Мы начали работу.", "Эээ.", "Всё хорошо."], prefix: "Итак,"))
    }

    @Test func segmentWhoseFinalTextNeverCameIsRemoved() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0))
        h.partial(0, "Да да")
        h.partial(0, "Да да")
        #expect(h.field == "Да да")
        // Segment 0 came out empty (no event); segment 1 is the next delivered.
        h.final(1, "Нет.")
        #expect(h.field == "Нет.")
        #expect(h.cursor.divergences == 1)
        h.partial(2, "Ещё раз")
        h.partial(2, "Ещё раз")
        h.finish()
        #expect(h.field == "Нет.")
    }

    @Test func confidentWordsWithRightContextGoInWithoutAgreement() {
        var h = Harness(policy: LiveInsertionPolicy(confidentWords: 0.9, confidentRightContext: 0.24))
        // First hypothesis: nothing agreed, but "Давай созвонимся" are confident and 0.3 s of audio follows them;
        // "завтра" is at the very edge of the audio (0.1 s) and waits.
        h.partial(0, "Давай созвонимся завтра", agreed: 0, confidence: [0.99, 0.97, 0.99], rightContext: [0.8, 0.3, 0.1])
        #expect(h.field == "Давай созвонимся")
        // A low-confidence word stops the run: "в" and "десять" wait although "десять" is confident.
        h.partial(0, "Давай созвонимся завтра в десять", agreed: 0, confidence: [0.99, 0.99, 0.95, 0.6, 0.99],
                  rightContext: [1.2, 0.9, 0.6, 0.4, 0.3])
        #expect(h.field == "Давай созвонимся завтра")
        h.final(0, "Давай созвонимся завтра в десять утра.")
        #expect(h.field == h.reference(["Давай созвонимся завтра в десять утра."]))
        #expect(h.cursor.divergences == 0)
    }

    @Test func confidentWordsAfterAgreedOnesAndTheirPunctuation() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 1, punctuationHold: 2, confidentWords: 0.9))
        h.partial(0, "Привет, как", confidence: [0.5, 0.5], rightContext: [0.6, 0.3])
        // Agreement alone (two equal hypotheses, hold 1, comma needs 2 stable words after it) inserts nothing yet;
        // a confident "Привет," with right context goes in with its comma, and "как" right after it.
        h.partial(0, "Привет, как у", confidence: [0.95, 0.99, 0.5], rightContext: [0.9, 0.6, 0.3])
        #expect(h.field == "Привет, как")
        h.final(0, "Привет, как у тебя дела?")
        #expect(h.field == h.reference(["Привет, как у тебя дела?"]))
        #expect(h.cursor.divergences == 0)
    }

    @Test func confidentWordsCanBeRequiredToAgree() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 1, confidentWords: 0.9, confidentRightContext: 0.2,
                                                    confidentNeedsAgreement: true))
        h.partial(0, "Раз два три", confidence: [0.99, 0.99, 0.99], rightContext: [1, 0.6, 0.3])
        #expect(h.field.isEmpty) // first hypothesis: nothing agreed
        h.partial(0, "Раз два три", confidence: [0.99, 0.99, 0.99], rightContext: [1.3, 0.9, 0.6])
        #expect(h.field == "Раз два три") // holdBack waived for confident agreed words
    }

    @Test func evidenceIsIgnoredWithoutAThresholdOrWhenItDoesNotMatchTheWords() {
        var h = Harness()
        h.partial(0, "Раз два три", agreed: 0, confidence: [1, 1, 1], rightContext: [1, 1, 1])
        #expect(h.field.isEmpty)
        var g = Harness(policy: LiveInsertionPolicy(confidentWords: 0.9))
        g.partial(0, "Раз два три", agreed: 0, confidence: [1, 1], rightContext: [1, 1])
        #expect(g.field.isEmpty)
    }

    @Test func textHelpers() {
        #expect(LiveInsertionCursor.agreedPrefix("Привет, как дела", "Привет, как делаешь") == "Привет, как")
        #expect(LiveInsertionCursor.agreedPrefix("Привет, как", "Привет, как дела") == "Привет, как")
        #expect(LiveInsertionCursor.agreedPrefix("Привет,", "Привет, как") == "Привет")
        #expect(LiveInsertionCursor.agreedPrefix(" да", " нет") == "")
        #expect(LiveInsertionCursor.remainder(of: "Привет, как дела?", after: "Привет как") == " дела?")
        #expect(LiveInsertionCursor.remainder(of: " один два", after: " один") == " два")
        #expect(LiveInsertionCursor.remainder(of: "один", after: "один два") == "")
    }
}

@Suite struct LiveInsertionPacingTests {
    @Test func slowAndPasteboardAppsGetCoarseChunks() {
        var pacing = LiveInsertionPacing()
        #expect(pacing.policy(app: "a", pasteboard: false) == .fine)
        #expect(pacing.policy(app: "a", pasteboard: true) == .coarse)
        for _ in 0..<5 { pacing.record(app: "slow", ms: 90) }
        pacing.record(app: "fast", ms: 6)
        #expect(pacing.policy(app: "slow", pasteboard: false) == .coarse)
        #expect(pacing.policy(app: "fast", pasteboard: false) == .fine)
    }
}

/// `TextStyle` (Settings → Диктовка: punctuation, capital letters) through live insertion: the field only grows, and
/// ends up with exactly what segment-wise insertion with the same style produces.
@Suite struct LiveInsertionStyleTests {
    /// Every field state is a prefix of the next: nothing was inserted and then taken back.
    private func onlyGrows(_ h: Harness) -> Bool {
        zip(h.history, h.history.dropFirst()).allSatisfy { $1.hasPrefix($0) }
    }

    private func dictate(_ h: inout Harness, _ segments: [String]) {
        for (index, final) in segments.enumerated() {
            let words = final.split(separator: " ").map(String.init)
            for n in 1...words.count {
                h.partial(index, words[..<n].joined(separator: " "))
                h.partial(index, words[..<n].joined(separator: " "))
            }
            h.final(index, final)
        }
    }

    @Test func withoutPunctuation() {
        var h = Harness(style: TextStyle(punctuation: false))
        let segments = ["Привет, как дела? Давай созвонимся в 10:30.", "Ну что, договорились — завтра в 3.5 часа?"]
        dictate(&h, segments)
        #expect(h.field == "Привет как дела давай созвонимся в 10:30 ну что договорились завтра в 3.5 часа")
        #expect(h.field == h.reference(segments))
        #expect(h.cursor.divergences == 0)
        #expect(onlyGrows(h))
    }

    @Test func withoutCapitals() {
        var h = Harness(prefix: "Готово.", style: TextStyle(capitalization: false, keepCase: ["Москва"]))
        let segments = ["Я в Москве. Москва большая, API работает.", "Завтра позвоню."]
        dictate(&h, segments)
        #expect(h.field == "Готово. я в Москве. Москва большая, API работает. завтра позвоню.")
        #expect(h.field == h.reference(segments, prefix: "Готово."))
        #expect(h.cursor.divergences == 0)
        #expect(onlyGrows(h))
    }

    @Test func neitherPunctuationNorCapitals() {
        var h = Harness(style: TextStyle(punctuation: false, capitalization: false))
        let segments = ["Эээ, привет! Как дела?", "Всё хорошо."]
        dictate(&h, segments)
        #expect(h.field == "привет как дела всё хорошо")
        #expect(h.field == h.reference(segments))
        #expect(onlyGrows(h))
    }

    @Test func punctuationIsNotWaitedForWithoutPunctuation() {
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0, punctuationHold: 2), style: TextStyle(punctuation: false))
        h.partial(0, "Привет, как")
        h.partial(0, "Привет, как")
        #expect(h.field == "Привет как") // with punctuation, «Привет,» would wait for two more stable words
    }

    @Test func punctuationIsWaitedForWithoutPunctuationWhenFillersGo() {
        // «Ну,» goes only with its comma: if the comma is dropped later, «Ну» stays and the final text no longer
        // continues what is in the field.
        var h = Harness(policy: LiveInsertionPolicy(holdBack: 0, punctuationHold: 2), discourse: true,
                        style: TextStyle(punctuation: false))
        h.partial(0, "Ну, давай")
        h.partial(0, "Ну, давай")
        #expect(h.field.isEmpty) // without the hold, «Давай» went in with «Ну,» removed
        h.partial(0, "Ну давай созвонимся")
        h.partial(0, "Ну давай созвонимся")
        h.final(0, "Ну давай созвонимся завтра.")
        #expect(h.field == h.reference(["Ну давай созвонимся завтра."]))
        #expect(h.cursor.divergences == 0)
    }
}
