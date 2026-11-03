import Testing
import SorokaCore
@testable import SorokaPipelines
import SorokaText

/// A field with the caret at the end, as the app's Accessibility field (or a pasteboard-only app).
@MainActor
private final class FakeField: InsertionField {
    var text: String
    var method: InsertionMethod
    var canReplace: Bool
    var inApp = false
    var app = "com.example.notes"
    private(set) var inserts: [String] = []
    var onInsert: (() -> Void)?

    init(_ text: String = "", method: InsertionMethod = .accessibility, canReplace: Bool = true) {
        self.text = text
        self.method = method
        self.canReplace = canReplace
    }

    func insert(_ string: String) async -> InsertionLanding {
        text += string
        inserts.append(string)
        onInsert?()
        return InsertionLanding(method: inApp ? .inApp : method, at: .now(), app: app)
    }

    func replaceBeforeCaret(_ old: String, with new: String) async -> Bool {
        guard canReplace, text.hasSuffix(old) else { return false }
        text = String(text.dropLast(old.count)) + new
        return true
    }

    func precedingText() -> String? { String(text.suffix(64)) }
    var insertsInApp: Bool { inApp }
    func frontmost() -> (app: String?, usesPasteboard: Bool) { (app, method == .pasteboard) }
}

@MainActor
private final class FakePresenter: InsertionPresenter {
    var partials = 0
    var finals: [String] = []
    func showPartial(stable: String, volatile: String, skipping: Int, pouring: Int) { partials += 1 }
    func showFinal(_ text: String, firstIndex: Int) { finals.append(text) }
}

private func partial(_ segment: Int, _ text: String, agreed: Int? = nil) -> DictationEvent {
    let words = text.split(separator: " ").map(String.init)
    return .partial(DictationPartial(stable: text, segment: segment, words: words, agreed: agreed ?? words.count))
}

private func segment(_ index: Int, _ text: String) -> DictationEvent {
    .segment(DictationSegment(index: index, text: text, cutAt: .now(), speechEndedAt: .now(), range: 0..<0,
                              atRelease: false, turnCommit: false))
}

private func stream(_ events: [DictationEvent]) -> AsyncStream<DictationEvent> {
    AsyncStream { continuation in
        for event in events { continuation.yield(event) }
        continuation.finish()
    }
}

/// A dictation: two segments, each preceded by growing partial hypotheses (what live insertion pours in early).
private let dictation: [DictationEvent] = [
    partial(0, "привет"), partial(0, "привет как"), partial(0, "привет как дела"), segment(0, "привет как дела"),
    partial(1, "сегодня"), partial(1, "сегодня хорошая"), partial(1, "сегодня хорошая погода"),
    segment(1, "сегодня хорошая погода"),
]

@MainActor
@Suite struct InsertionSessionTests {
    private func run(_ events: [DictationEvent], live: InsertionSession.Live, field: FakeField = FakeField(),
                     presenter: FakePresenter? = nil, recipe: DictationTextRecipe = DictationTextRecipe(),
                     pacer: LiveInsertionPacer? = nil,
                     capture: Bool = false) async -> (text: String, summary: InsertionSession.Summary) {
        let session = InsertionSession(field: field, presenter: presenter, recipe: recipe, live: live, pacer: pacer,
                                       captureText: capture)
        let summary = await session.run(stream(events))
        return (field.text, summary)
    }

    @Test func liveInsertionEndsWithTheSameTextAsSegmentWise() async {
        let off = await run(dictation, live: .off)
        let live = await run(dictation, live: .fixed(.fine))
        #expect(off.text == live.text)
        #expect(!off.text.isEmpty)
        #expect(off.summary.chunks == 0)
        #expect(live.summary.chunks > 0) // words went in before their segment was final
        #expect(live.summary.finished)
    }

    @Test func sameTextWithChatStyleCommandsAndSnippets() async {
        let snippets = SnippetExpander([.init(phrase: "моя почта", text: "me@example.com")])
        // Chat style (no capitals): the last sentence goes in without its period.
        let recipe = DictationTextRecipe(style: TextStyle(capitalization: false), commands: .russian, snippets: snippets)
        let events: [DictationEvent] = [
            partial(0, "напиши на"), partial(0, "напиши на моя почта"), segment(0, "Напиши на моя почта."),
            partial(1, "новая строка спасибо"), segment(1, "Новая строка спасибо."),
        ]
        let off = await run(events, live: .off, recipe: recipe)
        let live = await run(events, live: .fixed(.fine), recipe: recipe)
        #expect(off.text == live.text)
        #expect(off.text.contains("me@example.com"))
        #expect(!off.text.hasSuffix(".")) // chat style: the last sentence keeps no period
    }

    /// Two hypotheses agree on "Данных пока нет" (in the field at once: no hold-back), the final text differs.
    private let divergent: [DictationEvent] = [
        partial(0, "Данных пока нет"), partial(0, "Данных пока нет"), segment(0, "Данных пока не хватает."),
    ]

    @Test func divergentFinalTextIsCorrectedInPlace() async {
        let off = await run(divergent, live: .off)
        let live = await run(divergent, live: .fixed(LiveInsertionPolicy(holdBack: 0)))
        #expect(live.summary.divergences == 1)
        #expect(live.text == off.text)
        #expect(live.text == "Данных пока не хватает.")
    }

    @Test func aFieldThatCannotReplaceGetsTheRestAppended() async {
        let result = await run(divergent, live: .fixed(LiveInsertionPolicy(holdBack: 0)), field: FakeField(canReplace: false))
        #expect(result.summary.divergences == 1)
        #expect(result.text == "Данных пока нет хватает.")
    }

    @Test(.timeLimit(.minutes(1))) func cancelledSessionChangesNothingMore() async {
        // Live text of a segment whose final text never came: the end of a session takes it out again.
        let events: [DictationEvent] = [partial(0, "Да да"), partial(0, "Да да")]
        let policy = LiveInsertionPolicy(holdBack: 0)
        let finished = await run(events, live: .fixed(policy))
        #expect(finished.summary.finished)
        #expect(finished.text.isEmpty)

        // Cancelled (the dictation failed) once the live text is in: the field stays as it is.
        let (stream, continuation) = AsyncStream<DictationEvent>.makeStream()
        let (landed, landing) = AsyncStream<Void>.makeStream()
        let field = FakeField()
        field.onInsert = { landing.yield() }
        let session = InsertionSession(field: field, presenter: nil, recipe: DictationTextRecipe(), live: .fixed(policy))
        let task = Task { @MainActor in await session.run(stream) }
        for event in events { continuation.yield(event) }
        for await _ in landed { break }
        task.cancel()
        continuation.finish()
        let summary = await task.value
        #expect(!summary.finished)
        #expect(field.text == "Да да")
    }

    @Test func pasteboardUseAndCapturedTextAreReported() async {
        let field = FakeField(method: .pasteboard)
        let result = await run(dictation, live: .off, field: field, capture: true)
        #expect(result.summary.usedPasteboard)
        #expect(result.summary.insertedText == result.text)
        #expect(result.summary.lastLanded != nil)
    }

    @Test func tryItFieldGetsNoFinalOverlayAndIsNotCaptured() async {
        let field = FakeField()
        field.inApp = true
        let presenter = FakePresenter()
        let result = await run(dictation, live: .off, field: field, presenter: presenter, capture: true)
        #expect(!result.text.isEmpty)
        #expect(presenter.finals.isEmpty)
        #expect(presenter.partials > 0)
        #expect(result.summary.insertedText.isEmpty)
        #expect(!result.summary.usedPasteboard)
    }

    @Test func appFieldShowsEachSegmentsFinalText() async {
        let presenter = FakePresenter()
        _ = await run(dictation, live: .off, presenter: presenter)
        #expect(presenter.finals.count == 2)
    }

    @Test func pacingLearnsTheAppsInsertionCost() async {
        let pacer = LiveInsertionPacer()
        let field = FakeField()
        let off = await run(dictation, live: .off)
        let paced = await run(dictation, live: .paced, field: field, pacer: pacer)
        #expect(paced.text == off.text)
        #expect(pacer.pacing.costMs[field.app] != nil)
    }

    @Test func pacingLearnsAlsoWithoutLiveInsertion() async {
        // Live insertion off (e.g. no streaming partials on a hot Mac): the cost is still learned for later.
        let pacer = LiveInsertionPacer()
        let field = FakeField()
        _ = await run(dictation, live: .off, field: field, pacer: pacer)
        #expect(pacer.pacing.costMs[field.app] != nil)
    }
}
