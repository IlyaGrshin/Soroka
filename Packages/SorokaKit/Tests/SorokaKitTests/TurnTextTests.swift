import Foundation
import Testing
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaPipelines
import SorokaText

@Suite struct TurnTextRuleTests {
    @Test(arguments: [
        ("Перенеси встречу на четверг.", TurnTextCue.complete),
        ("Ты придёшь завтра?", .complete),
        ("Отлично!", .complete),
        ("Сначала проверим отчёт, «Зелёная миля».", .complete),
        ("Купи, пожалуйста, молоко, хлеб и", .incomplete),
        ("Я хотел сказать, что", .incomplete),
        ("Встреча переносится на", .incomplete),
        ("Ну вот.", .incomplete),          // a hesitation with a period the model added
        ("Значит,", .incomplete),
        ("Список такой:", .incomplete),
        ("Мне кажется", .neutral),
        ("Ну, вот я думаю, что нам надо", .neutral),
        ("И так далее…", .neutral),
        ("", .neutral),
        ("   ", .neutral),
    ])
    func russian(text: String, expected: TurnTextCue) {
        #expect(TurnTextRule.cue(text) == expected, "\(text)")
    }

    @Test func questionWordEndsAQuestion() {
        #expect(TurnTextRule.cue("Что?") == .complete)
        #expect(TurnTextRule.cue("А где?") == .complete)
        #expect(TurnTextRule.cue("Я думаю, что") == .incomplete)
    }

    @Test func otherLanguagesHaveNoCue() {
        #expect(TurnTextRule.cue("Move the meeting to Thursday.", russian: false) == .neutral)
    }
}

@Suite struct TurnPolicyTests {
    static var options: DictationOptions {
        var o = DictationOptions()
        o.turnThreshold = 0.7
        o.turnTextThreshold = 0.5
        o.turnHoldOnNeutral = true
        return o
    }

    typealias Dec = TurnPolicy.Decision

    @Test func detectorAlone() {
        #expect(TurnPolicy.decide(probability: 0.8, cue: nil, options: Self.options) == Dec(commit: true, hold: false))
        #expect(TurnPolicy.decide(probability: 0.3, cue: nil, options: Self.options) == Dec(commit: false, hold: true))
    }

    @Test func textAlone() {
        #expect(TurnPolicy.decide(probability: nil, cue: .complete, options: Self.options) == Dec(commit: true, hold: false))
        #expect(TurnPolicy.decide(probability: nil, cue: .neutral, options: Self.options) == Dec(commit: false, hold: false))
        #expect(TurnPolicy.decide(probability: nil, cue: .incomplete, options: Self.options) == Dec(commit: false, hold: true))
    }

    @Test func fusion() {
        // Text says complete: P ≥ turnTextThreshold commits; below it the fixed pause decides (no long wait).
        #expect(TurnPolicy.decide(probability: 0.6, cue: .complete, options: Self.options) == Dec(commit: true, hold: false))
        #expect(TurnPolicy.decide(probability: 0.05, cue: .complete, options: Self.options) == Dec(commit: false, hold: false))
        // Text says unfinished: never commit early, even when the detector is sure.
        #expect(TurnPolicy.decide(probability: 0.95, cue: .incomplete, options: Self.options) == Dec(commit: false, hold: true))
        // No clue from the text: never early, wait longer (hesitations end without a clue: «я думаю, что нам надо»).
        #expect(TurnPolicy.decide(probability: 0.95, cue: .neutral, options: Self.options) == Dec(commit: false, hold: true))
        #expect(TurnPolicy.decide(probability: 0.3, cue: .neutral, options: Self.options) == Dec(commit: false, hold: true))
        var o = Self.options
        o.turnHoldOnNeutral = false
        #expect(TurnPolicy.decide(probability: 0.3, cue: .neutral, options: o) == Dec(commit: false, hold: false))
    }
}

/// Always returns the same text (a hypothesis that ends a certain way).
final class FixedTextEngine: ASREngine, Sendable {
    let descriptor = EngineDescriptor(id: "fixed", languages: [.ru], backend: .system, quantization: "none",
                                      sizeBytes: 0, streaming: false)
    let text: String
    init(_ text: String) { self.text = text }
    func prepare() async throws {}
    func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        Transcription(text: text, audioDuration: Double(samples.count) / 16_000)
    }
}

@Suite struct TurnTextPipelineTests {
    static func run(_ text: String, pause: Double, configure: (inout DictationOptions) -> Void) async throws
        -> (segments: [DictationSegment], checks: [TurnCheck]) {
        var options = DictationOptions()
        options.removeFillers = false
        options.minSegment = 0.5
        options.turnTextCue = true
        configure(&options)
        let pipeline = DictationPipeline(engine: FixedTextEngine(text),
                                         source: ScriptedAudioSource(samples: TurnDetectionPipelineTests.audio(pause: pause)),
                                         options: options)
        let stream = try await pipeline.begin(trace: TraceContext())
        let collector = Task { () -> [DictationSegment] in
            var got: [DictationSegment] = []
            for await event in stream { if case .segment(let s) = event { got.append(s) } }
            return got
        }
        _ = try await pipeline.end(trace: TraceContext())
        return (await collector.value, await pipeline.turnChecks)
    }

    @Test func finishedSentenceCommitsBeforeMinPause() async throws {
        // 0.3 s pauses are shorter than minPause: only the text cue can cut them.
        let (segments, checks) = try await Self.run("Перенеси встречу на четверг.", pause: 0.3) { _ in }
        #expect(segments.count == 3)
        #expect(segments.filter(\.turnCommit).count == 3)
        #expect(checks.allSatisfy { $0.cue == .complete && $0.probability == nil })
        #expect(checks.first?.pause != nil)
    }

    @Test func danglingConjunctionWaitsLonger() async throws {
        // 0.5 s pauses would be cut by minPause; a hypothesis ending with «и» stretches the cut pause to 0.8 s.
        let (segments, checks) = try await Self.run("Купи молоко и", pause: 0.5) { $0.incompletePause = 0.8 }
        #expect(segments.count == 1)
        #expect(checks.allSatisfy { $0.cue == .incomplete && $0.decision.hold })
    }

    @Test func offByDefault() async throws {
        let (segments, checks) = try await Self.run("Перенеси встречу на четверг.", pause: 0.3) { $0.turnTextCue = false }
        #expect(checks.isEmpty)
        #expect(segments.filter { !$0.atRelease }.count == 1)
    }
}
