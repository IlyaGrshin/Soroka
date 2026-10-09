import Foundation
import Testing
@testable import SorokaInference

@Suite struct InferenceTests {
    @Test func ctcGreedyCollapsesRepeatsAndBlanks() {
        let vocab = Vocabulary(pieces: ["<blank>", "▁при", "вет", "▁мир", "."], blankID: 0)
        let decoder = CTCGreedyDecoder(vocabulary: vocab, frameDuration: 0.04)
        // frames: при при <b> вет <b> ▁мир . .
        let ids = [1, 1, 0, 2, 0, 3, 4, 4]
        var logits = [Float](repeating: 0, count: ids.count * 5)
        for (t, id) in ids.enumerated() { logits[t * 5 + id] = 1 }
        let out = logits.withUnsafeBufferPointer { decoder.decode(logits: $0, frames: ids.count, vocabSize: 5) }
        #expect(out.text == "привет мир.")
        #expect(out.words.count == 2)
        #expect(out.words[0].start == 0)
    }

    @Test func logMelShapeAndSine() throws {
        let config = FrontendConfig(sampleRate: 16_000, nFFT: 320, winLength: 320, hopLength: 160, nMels: 2,
                                    window: "hann", center: true, padMode: "reflect", power: 2, logType: "ln",
                                    logClampMin: 1e-9, logOffset: 0, normalize: "none")
        // Two filters: low band (bins 0..79) and high band (80..160).
        var filters = [Float](repeating: 0, count: 2 * 161)
        for k in 0..<80 { filters[k] = 1 }
        for k in 80..<161 { filters[161 + k] = 1 }
        let frontend = try LogMelFrontend(config: config, filters: filters)
        let tone = (0..<16_000).map { Float(sin(2 * Double.pi * 1_000 * Double($0) / 16_000)) } // 1 kHz → bin 20
        let (values, frames) = frontend.features(tone)
        #expect(frames == 101)
        #expect(values.count == 2 * frames)
        #expect(values[50] > values[frames + 50] + 5) // low band ≫ high band
    }

    /// n_fft = 400 is not supported by vDSP DFT → BLAS basis path; compare with a naive DFT power spectrum.
    @Test func blasDFTPathMatchesNaiveDFT() throws {
        let nFFT = 400, bins = 201
        let config = FrontendConfig(sampleRate: 16_000, nFFT: nFFT, winLength: nFFT, hopLength: 160, nMels: bins,
                                    window: "hann", center: false, padMode: "constant", power: 2, logType: "ln",
                                    logClampMin: 1e-12, logOffset: 0, normalize: "none")
        // Identity "filterbank": mel == power spectrum.
        var identity = [Float](repeating: 0, count: bins * bins)
        for k in 0..<bins { identity[k * bins + k] = 1 }
        let frontend = try LogMelFrontend(config: config, filters: identity)
        let signal = (0..<800).map { Float(sin(Double($0) * 0.37) + 0.5 * cos(Double($0) * 1.3)) }
        let (values, frames) = frontend.features(signal)
        #expect(frames == 3)
        let window = (0..<nFFT).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(nFFT)) }
        for t in 0..<frames {
            var expected = [Double](repeating: 0, count: bins)
            for k in 0..<bins {
                var re = 0.0, im = 0.0
                for n in 0..<nFFT {
                    let x = Double(signal[t * 160 + n]) * window[n]
                    re += x * cos(2 * Double.pi * Double(n * k) / Double(nFFT))
                    im -= x * sin(2 * Double.pi * Double(n * k) / Double(nFFT))
                }
                expected[k] = re * re + im * im
            }
            let peak = expected.max()!
            for k in 0..<bins {
                let got = exp(Double(values[k * frames + t]))
                // Power agrees to float32 precision relative to the spectrum peak.
                #expect(abs(got - expected[k]) <= 1e-4 * peak)
            }
        }
    }
}

@Suite struct ContextBiasingTests {
    let pieces = ["<unk>", "▁", "а", "б", "в", "▁а", "▁аб", "аб", "бв", "▁в", "в▁"]

    @Test func longestMatchAndViterbi() {
        let greedy = SentencePieceEncoder(pieces: pieces)
        #expect(greedy.encode("абв") == [6, 4])            // ▁аб в
        #expect(greedy.encode("а в") == [5, 9])            // ▁а ▁в
        #expect(greedy.encode("аг") == nil)                // г is not covered
        // Scores make "▁а" + "бв" the best segmentation.
        var scores = [Float](repeating: -10, count: pieces.count)
        scores[5] = -1; scores[8] = -1; scores[6] = -5
        let viterbi = SentencePieceEncoder(pieces: pieces, scores: scores)
        #expect(viterbi.encode("абв") == [5, 8])
    }

    @Test func boostingTreeBonusesAndRevert() {
        // Phrases [1, 2, 3] and [2, 4]; weight 1.
        let tree = PhraseBoostingTree(phrases: [[1, 2, 3], [2, 4]], weight: 1)
        #expect(tree.phraseCount == 2)
        #expect(tree.bonus(0, 1) == 1)
        let s1 = tree.next(0, 1)
        #expect(tree.bonus(s1, 2) == 1)
        let s12 = tree.next(s1, 2)
        #expect(tree.bonus(s12, 3) == 1)                   // completes [1, 2, 3]
        #expect(tree.bonus(s12, 9) == -2)                  // breaking the match takes back both tokens
        #expect(tree.bonus(s12, 4) == 0)                   // failure link [1, 2] → [2]: 4 completes [2, 4] (2 − 2)
        let done = tree.next(s12, 3)
        #expect(tree.bonus(done, 9) == 0)                  // a completed phrase is banked
        #expect(tree.bonus(0, 9) == 0)
    }

    @Test func boostingTreeWeightsPerPhrase() {
        // [1, 2] at weight 3 (the user's term) and [1, 5] at 1 (built-in): the shared token takes the higher weight.
        let tree = PhraseBoostingTree(phrases: [([1, 2], 3), ([1, 5], 1)])
        #expect(tree.weight == 3)
        #expect(tree.bonus(0, 1) == 3)
        let s1 = tree.next(0, 1)
        #expect(tree.bonus(s1, 2) == 3)
        #expect(tree.bonus(s1, 5) == 1)
        #expect(tree.bonus(s1, 9) == -3)
        let light = PhraseBoostingTree(phrases: [([7, 8], 1.25)])
        #expect(light.bonus(0, 7) == 1.25 && light.bonus(light.next(0, 7), 8) == 1.25)
    }

    @Test func boostingTreeInflectionSlack() {
        // One phrase of three 2-character tokens; with slack 2 the stem is the first two tokens.
        let tree = PhraseBoostingTree(phrases: [[1, 2, 3]], weight: 1, tokenLength: { _ in 2 }, inflectionSlack: 2)
        let stem = tree.next(tree.next(0, 1), 2)
        #expect(tree.bonus(stem, 3) == 0)                  // the ending is left to the model
        #expect(tree.bonus(stem, 7) == 0)                  // another ending keeps the stem bonus
    }

    @Test func biasedChoicePrefersPhraseContinuation() {
        let tree = PhraseBoostingTree(phrases: [[1, 2]], weight: 2)
        // Blank is id 3. Token 0 is the raw best non-blank; in state [1] token 2 gets +2, other tokens −2.
        let logits: [Float] = [5, 0, 4, 9]
        let s1 = tree.next(0, 1)
        logits.withUnsafeBufferPointer { p in
            #expect(tree.biasedArgmax(p.baseAddress!, count: 3, state: 0) == 0)
            #expect(tree.biasedArgmax(p.baseAddress!, count: 3, state: s1) == 2)
            #expect(tree.choose(p.baseAddress!, blank: 3, rawBest: 3, state: s1, overBlank: false) == 3)
            #expect(tree.choose(p.baseAddress!, blank: 3, rawBest: 3, state: s1, overBlank: true) == 3)  // 4 + 2 < 9
        }
        let close: [Float] = [5, 0, 7.5, 9]
        close.withUnsafeBufferPointer { p in
            #expect(tree.choose(p.baseAddress!, blank: 3, rawBest: 3, state: s1, overBlank: true) == 2)  // 7.5 + 2 > 9
        }
    }
}
