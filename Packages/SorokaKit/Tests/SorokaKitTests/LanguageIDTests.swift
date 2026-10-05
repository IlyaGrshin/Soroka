import Foundation
import Testing
import SorokaCore
@testable import SorokaCalls
@testable import SorokaInference

/// Echoes the audio length of each call ("<n> s") — lets tests see which span of audio a turn covered.
final class LengthEngine: ASREngine, @unchecked Sendable {
    let descriptor = EngineDescriptor(id: "length", languages: [.ru], backend: .system, quantization: "none",
                                      sizeBytes: 0, streaming: false)
    func prepare() async throws {}
    func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        Transcription(text: String(format: "%.2f", Double(samples.count) / 16_000), audioDuration: Double(samples.count) / 16_000)
    }
}

@Suite struct LanguageIDTests {
    @Test func decodeStatsFromLogits() {
        var stats = DecodeStats()
        // Confident blank step, then an emission of token 0 at p = 0.75.
        stats.add(logits: [0, -20, 20], blank: 2, chosen: 2)
        stats.add(logits: [Float(log(3.0)), 0, -50], blank: 2, chosen: 0)
        #expect(stats.steps == 2 && stats.emitted == 1)
        #expect(abs(stats.meanEmitLogProb - log(0.75)) < 1e-6)
        #expect(abs(stats.meanMaxProb - 0.875) < 1e-6)
        #expect(abs(stats.meanBlankProb - 0.5) < 1e-6)
        #expect(stats.unsureEmissions == 0)
    }

    @Test func confidentRecognizerWins() {
        var sure = DecodeStats(), unsure = DecodeStats()
        for _ in 0..<20 { sure.add(logits: [8, 0, 0, 0], blank: 3, chosen: 0); unsure.add(logits: [1, 0.8, 0.6, 0], blank: 3, chosen: 0) }
        sure.frames = 50; unsure.frames = 50
        #expect(LanguageIdentifier.probabilityRU(ru: sure, ruChars: 20, en: unsure, enChars: 20, seconds: 2) > 0.5)
        #expect(LanguageIdentifier.probabilityRU(ru: unsure, ruChars: 20, en: sure, enChars: 20, seconds: 2) < 0.5)
    }

    @Test func evidenceKeepsSpeakerLanguageUnlessConfident() {
        typealias D = LanguageIdentifier.Decision
        var e = LanguageEvidence()
        #expect(e.language == nil)
        #expect(e.choose(D(language: .en, probabilityRU: 0.3, seconds: 2)) == .en) // no history: the clip decides
        e.add(D(language: .ru, probabilityRU: 0.98, seconds: 5))
        e.add(D(language: .ru, probabilityRU: 0.9, seconds: 5))
        #expect(e.language == .ru)
        #expect(e.choose(D(language: .en, probabilityRU: 0.2, seconds: 3)) == .ru)      // unsure: speaker wins
        #expect(e.choose(D(language: .en, probabilityRU: 0.001, seconds: 3)) == .en)    // confident switch
        #expect(e.choose(D(language: .en, probabilityRU: 0.001, seconds: 0.8)) == .ru)  // too short to override
        // One extreme clip can't outvote the history (clipped log-odds).
        e.add(D(language: .en, probabilityRU: 1e-9, seconds: 2))
        #expect(e.language == .ru)
    }

    @Test func exclusiveTurnsSplitOverlap() {
        // 0–1 s speaker 0; 0.5–1.5 s speaker 1 (stronger in the overlap); 1.6–2 s speaker 0.
        var probs = [[Float]](repeating: [0, 0], count: 200)
        for t in 0..<100 { probs[t][0] = 0.9 }
        for t in 50..<150 { probs[t][1] = 0.95 }
        for t in 160..<200 { probs[t][0] = 0.9 }
        let turns = NemotronDiarizer.exclusiveTurns(probs)
        #expect(turns.map(\.speaker) == [0, 1, 0])
        #expect(abs(turns[0].end - 0.5) < 1e-9 && abs(turns[1].start - 0.5) < 1e-9 && abs(turns[1].end - 1.5) < 1e-9)
        // Bridging: a short pause of the same speaker is not a new turn.
        var gap = [[Float]](repeating: [0.9, 0], count: 100)
        for t in 40..<60 { gap[t][0] = 0.1 }
        #expect(NemotronDiarizer.exclusiveTurns(gap, bridge: 0.5).count == 1)
        #expect(NemotronDiarizer.exclusiveTurns(gap).count == 2)
    }

    @Test func finalPassFallbackPadsTurnsWithinGaps() async throws {
        let audio = [Float](repeating: 0.1, count: 10 * 16_000)
        let turns = [SpeakerTurn(start: 1, end: 2, speaker: 3), SpeakerTurn(start: 2.1, end: 4, speaker: 5),
                     SpeakerTurn(start: 6, end: 6.2, speaker: 3)]
        let recognizers = CallRecognizers(ru: nil, en: nil, fallback: LengthEngine())
        let out = try await CallFinalPass.transcribeByTurns(audio, turns: turns, recognizers: recognizers, pad: 0.15)
        // Turn 1: 0.85–2.05 (padded, cut at the gap's middle); turn 2: 2.05–4.15; turn 3 (0.2 s + pads = 0.5 s).
        #expect(out.map(\.text) == ["1.20", "2.10", "0.50"])
        #expect(out.map(\.speaker) == [.remote(0), .remote(1), .remote(0)])
        #expect(out[0].start == 1 && out[1].end == 4)
    }
}
