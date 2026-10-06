import Foundation
import Testing
@testable import SorokaCalls
@testable import SorokaInference
@testable import SorokaReference

@Suite struct LiveSpeakerTests {
    /// Frames of a speaker (scores one-hot over 2 speakers), nil = silence.
    func frames(_ pattern: [(Int?, Int)]) -> [[Float]] {
        pattern.flatMap { speaker, count in
            Array(repeating: (0..<2).map { $0 == speaker ? Float(0.9) : 0.05 }, count: count)
        }
    }

    func run(_ smoother: inout SpeakerTurnSmoother, _ scores: [[Float]]) -> [SpeakerSpan] {
        var spans: [SpeakerSpan] = []
        for s in scores {
            for span in smoother.push(s) {
                if let last = spans.last, last.speaker == span.speaker, abs(last.end - span.start) < 0.01 {
                    spans[spans.count - 1].end = span.end
                } else {
                    spans.append(span)
                }
            }
        }
        spans += smoother.finish()
        return spans
    }

    @Test func smootherIgnoresBlipsAndConfirmsTurns() {
        var smoother = SpeakerTurnSmoother(step: 0.1, config: .init(minTurn: 0.5))
        // A: 2 s, B blip 0.2 s, A 1 s, pause, B 2 s.
        let spans = run(&smoother, frames([(0, 20), (1, 2), (0, 10), (nil, 5), (1, 20)]))
        #expect(spans.map(\.speaker) == [0, 1])
        #expect(abs(spans[0].start - 0) < 1e-9 && abs(spans[0].end - 3.2) < 1e-9)
        #expect(abs(spans[1].start - 3.7) < 1e-9 && abs(spans[1].end - 5.7) < 1e-9)
    }

    @Test func rawSmootherFollowsEveryFrame() {
        var smoother = SpeakerTurnSmoother(step: 0.1, config: .init(minTurn: 0, margin: 0))
        #expect(run(&smoother, frames([(0, 5), (1, 1), (0, 5)])).map(\.speaker) == [0, 1, 0])
    }

    @Test func smootherHoldsFramesOnlyWhileUndecided() {
        var smoother = SpeakerTurnSmoother(step: 0.1, config: .init(minTurn: 0.5))
        _ = run(&smoother, frames([(0, 10)]))
        var s = SpeakerTurnSmoother(step: 0.1, config: .init(minTurn: 0.5))
        for f in frames([(0, 10), (1, 3)]) { _ = s.push(f) }
        #expect(abs(s.decidedUntil - 1.0) < 1e-9) // 0.3 s of B held
    }

    @Test func clustersOpenSpeakersAndKeepThemApart() {
        var clusters = OnlineSpeakerClusters(config: .init(newSpeaker: 0.4, maxSpeakers: 3))
        let a: [Float] = [1, 0, 0, 0], a2: [Float] = [0.9, 0.2, 0, 0], b: [Float] = [0, 1, 0, 0], c: [Float] = [0, 0, 1, 0]
        #expect(clusters.assign([a], weight: [3], canCreate: [true], update: [true]) == [0])
        #expect(clusters.assign([b, a2], weight: [3, 3], canCreate: [true, true], update: [true, true]) == [1, 0])
        // A short (can't create) unknown voice is not attributed instead of stealing a cluster.
        #expect(clusters.assign([a, c], weight: [8, 1], canCreate: [true, false], update: [true, false]) == [0, nil])
        #expect(clusters.assign([c], weight: [3], canCreate: [true], update: [true]) == [2])
        // At the cap, an unknown voice joins its nearest cluster above the floor, or none.
        #expect(clusters.assign([[0.3, 0, 0, 1]], weight: [3], canCreate: [true], update: [false]) == [0])
        #expect(clusters.assign([[0, 0, 0, 1]], weight: [3], canCreate: [true], update: [false]) == [nil])
    }

    @Test func alignerSplitsWordsByLabelledTime() {
        var aligner = CaptionSpeakerAligner()
        let words = [StreamWord(text: "привет", start: 0.2, end: 0.6), StreamWord(text: "как", start: 0.7, end: 0.9),
                     StreamWord(text: "хорошо", start: 1.5, end: 1.9)]
        // Words arrive before their labels: held.
        #expect(aligner.add(words: words).isEmpty)
        #expect(aligner.pendingText == " привет как хорошо")
        let first = aligner.add(LiveSpeakerLabels(spans: [SpeakerSpan(start: 0, end: 1.2, speaker: 0)], decidedUntil: 1.2))
        #expect(first == [.init(speaker: 0, text: " привет как")])
        let second = aligner.add(LiveSpeakerLabels(spans: [SpeakerSpan(start: 1.4, end: 2.8, speaker: 1)], decidedUntil: 2.8))
        #expect(second == [.init(speaker: 1, text: " хорошо")])
        #expect(aligner.speaker == 1)
    }

    @Test func alignerGivesTurnInitialWordToTheNewSpeaker() {
        var aligner = CaptionSpeakerAligner()
        // The labeller confirms speaker 1 only 0.2 s into "давай": without the onset rule it sticks to speaker 0.
        _ = aligner.add(words: [StreamWord(text: "ну", start: 0.3, end: 0.8), StreamWord(text: "давай", start: 1.1, end: 1.5),
                                StreamWord(text: "начнём", start: 1.6, end: 2.1)])
        let pieces = aligner.add(LiveSpeakerLabels(spans: [SpeakerSpan(start: 0, end: 1.3, speaker: 0),
                                                           SpeakerSpan(start: 1.3, end: 2.5, speaker: 1)], decidedUntil: 2.5))
        #expect(pieces == [.init(speaker: 0, text: " ну"), .init(speaker: 1, text: " давай начнём")])
    }

    @Test func alignerReleasesStaleWordsWithCurrentSpeaker() {
        var aligner = CaptionSpeakerAligner(maxHold: 1.0)
        _ = aligner.add(LiveSpeakerLabels(spans: [SpeakerSpan(start: 0, end: 1, speaker: 0)], decidedUntil: 1))
        // Labels stall; a word 1.5 s older than the newest one is released with the current speaker.
        let out = aligner.add(words: [StreamWord(text: "раз", start: 1.2, end: 1.5), StreamWord(text: "два", start: 2.8, end: 3.0)])
        #expect(out == [.init(speaker: 0, text: " раз")])
        #expect(aligner.add(text: " three") == [.init(speaker: 0, text: " два"), .init(speaker: 0, text: " three")])
    }

    @Test func alignerPiecesCarryWordTimes() {
        var aligner = CaptionSpeakerAligner()
        _ = aligner.add(words: [StreamWord(text: "привет", start: 0.2, end: 0.6), StreamWord(text: "как", start: 0.7, end: 0.9)])
        let pieces = aligner.add(LiveSpeakerLabels(spans: [SpeakerSpan(start: 0, end: 1.2, speaker: 0)], decidedUntil: 1.2))
        #expect(pieces.first?.start == 0.2)
        #expect(pieces.first?.end == 0.9)
    }

    /// Developer word latencies: first seen (any word at the position, volatile counts) vs committed.
    @Test func captionWordMeterMeasuresFirstSeenAndCommit() {
        var meter = CaptionWordMeter()
        let a = StreamWord(text: "раз", start: 0.1, end: 0.5), b = StreamWord(text: "два", start: 0.6, end: 1.0)
        // t = 0.7: "раз" shown as volatile; t = 1.2: "два" volatile too; t = 1.6: both committed.
        #expect(meter.apply(committed: [], volatile: [a], now: 0.7).committed.isEmpty)
        _ = meter.apply(committed: [], volatile: [a, b], now: 1.2)
        let out = meter.apply(committed: [a, b], volatile: [], now: 1.6)
        #expect(out.firstSeen.map { ($0 * 10).rounded() / 10 } == [200, 200])
        #expect(out.committed.map { ($0 * 10).rounded() / 10 } == [1100, 600])
        // The next word's position starts fresh after the commit.
        let c = StreamWord(text: "три", start: 1.7, end: 2.0)
        #expect(meter.apply(committed: [c], volatile: [], now: 2.3).firstSeen.map { ($0 * 10).rounded() / 10 } == [300])
    }
}
