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
