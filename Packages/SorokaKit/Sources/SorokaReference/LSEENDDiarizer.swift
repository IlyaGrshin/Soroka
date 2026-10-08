import Accelerate
import CoreAI
import Foundation
import SorokaInference
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// LS-EEND (MIT) streaming end-to-end diarization on Core AI (CPU), port of
/// `Tools/convert/diarization/ls_eend_stream.py`: 8 kHz logmel23 + causal cumulative mean normalization + splice ±7,
/// one model step per 100 ms with explicit recurrent state; outputs lag by 9 steps (0.9 s) + 70 ms splice lookahead.
@available(macOS 27, *)
public final class LSEENDDiarizer: @unchecked Sendable {
    static let rate = 8_000.0, win = 200, hop = 80, nFFT = 256, context = 7, sub = 10, delay = 9, mels = 23, bins = 129
    static let stateNames = ["enc_kv", "enc_scale", "enc_conv", "cnn_buf", "dec_kv", "dec_scale"]

    let runner: CoreAIRunner
    /// State shapes read from the model (the number of speaker slots differs per checkpoint: dih3 12, ami 6).
    let stateShapes: [[Int]]
    let window: [Float]  // [256], Hann(200) centered
    let mel: [Float]     // [23 × 129]

    public init(directory: URL, file: String = "ls_eend_dih3_step_fp16.aimodel") async throws {
        let runner = try await CoreAIRunner(url: directory.appending(path: file), computeUnit: .cpu)
        var shapes: [[Int]] = []
        for name in Self.stateNames {
            guard let shape = runner.inputShape(name) else { throw SorokaError.invalidModel("\(file): no input '\(name)'") }
            shapes.append(shape)
        }
        self.runner = runner
        stateShapes = shapes
        let w = try LogMelFrontend.readFloats(directory.appending(path: "frontend_window_200.f32"))
        var padded = [Float](repeating: 0, count: Self.nFFT)
        padded.replaceSubrange((Self.nFFT - Self.win) / 2..<(Self.nFFT - Self.win) / 2 + Self.win, with: w)
        window = padded
        mel = try LogMelFrontend.readFloats(directory.appending(path: "frontend_mel_23x129.f32"))
    }

    public func makeStream() throws -> Stream { try Stream(model: self) }

    /// Offline convenience: streams the whole file, then turns frame activities into turns.
    public func diarize(_ audio16k: [Float], median: Int = 11) async throws -> [SpeakerTurn] {
        let stream = try makeStream()
        _ = try await stream.feed(audio16k)
        _ = try await stream.finish()
        return Self.turns(stream.activity, median: median)
    }

    /// Frame activities (10 Hz, `probs > 0.5`, median-filtered) → contiguous turns per speaker slot.
    public static func turns(_ probs: [[Float]], median: Int = 11, threshold: Float = 0.5) -> [SpeakerTurn] {
        guard let slots = probs.first?.count else { return [] }
        var out: [SpeakerTurn] = []
        let h = median / 2
        for s in 0..<slots {
            let active = probs.map { $0[s] > threshold ? Float(1) : 0 }
            let filtered = median <= 1 ? active : active.indices.map { t -> Float in
                let window = (t - h...t + h).map { $0 >= 0 && $0 < active.count ? active[$0] : 0 }.sorted()
                return window[window.count / 2]
            }
            var start: Int?
            for t in 0...filtered.count {
                let on = t < filtered.count && filtered[t] > 0.5
                if on, start == nil { start = t }
                if !on, let b = start { out.append(SpeakerTurn(start: Double(b) * 0.1, end: Double(t) * 0.1, speaker: s)); start = nil }
            }
        }
        return out.sorted { $0.start < $1.start }
    }

    /// Incremental session: `feed` 16 kHz audio, get per-100 ms speaker activities as soon as they are final.
    public final class Stream: @unchecked Sendable {
        let model: LSEENDDiarizer
        let resampler: StreamingResampler
        private var audio: [Float] = Array(repeating: 0, count: LSEENDDiarizer.nFFT / 2) // center padding
        private var melFrames: [[Float]] = []   // CMN-normalized log-mel frames (10 ms)
        private var cumulative = [Double](repeating: 0, count: LSEENDDiarizer.mels)
        private var nextSplice = 0              // next 10 ms frame index to splice (multiples of `sub`)
        private var steps = 0
        private var state: [NDArray]
        private var finished = false
        private var realSamples = 0
        /// Speaker activity per 100 ms frame [frame][slot] (probabilities).
        public private(set) var activity: [[Float]] = []

        init(model: LSEENDDiarizer) throws {
            self.model = model
            resampler = try StreamingResampler(inputRate: 16_000, outputRate: LSEENDDiarizer.rate)
            state = zip(LSEENDDiarizer.stateNames, model.stateShapes).map { _, shape in
                NDArray.copying([Float](repeating: 0, count: shape.reduce(1, *)), shape: shape, scalarType: .float32)
            }
        }

        /// Returns activities for the 100 ms frames finalized by this audio.
        public func feed(_ samples16k: [Float]) async throws -> [[Float]] {
            let samples = resampler.process(samples16k)
            realSamples += samples.count
            audio += samples
            computeMelFrames(final: false)
            return try await runSteps(final: false)
        }

        /// Flushes the 7-frame splice lookahead and the 9-step decoder delay.
        public func finish() async throws -> [[Float]] {
            guard !finished else { return [] }
            finished = true
            audio += [Float](repeating: 0, count: LSEENDDiarizer.nFFT / 2)
            computeMelFrames(final: true)
            return try await runSteps(final: true)
        }

        private func computeMelFrames(final: Bool) {
            let n = LSEENDDiarizer.nFFT, hop = LSEENDDiarizer.hop
            // Frame i covers padded audio [i·hop, i·hop + nFFT); total frames = 1 + N / hop (drop last if N % hop == 0).
            let total = final ? 1 + realSamples / hop - (realSamples % hop == 0 ? 1 : 0) : Int.max
            guard let dft = try? vDSP.DiscreteFourierTransform(previous: nil, count: n, direction: .forward,
                                                                transformType: .complexComplex, ofType: Float.self) else { return }
            let zeros = [Float](repeating: 0, count: n)
            var re = zeros, im = zeros, frame = zeros
            var power = [Float](repeating: 0, count: LSEENDDiarizer.bins)
            var mel = [Float](repeating: 0, count: LSEENDDiarizer.mels)
            while melFrames.count < total, melFrames.count * hop + n <= audio.count {
                let start = melFrames.count * hop
                audio.withUnsafeBufferPointer { a in
                    vDSP.multiply(UnsafeBufferPointer(rebasing: a[start..<start + n]), model.window, result: &frame)
                }
                dft.transform(inputReal: frame, inputImaginary: zeros, outputReal: &re, outputImaginary: &im)
                for k in 0..<LSEENDDiarizer.bins { power[k] = re[k] * re[k] + im[k] * im[k] }
                vDSP_mmul(model.mel, 1, power, 1, &mel, 1, vDSP_Length(LSEENDDiarizer.mels), 1, vDSP_Length(LSEENDDiarizer.bins))
                let t = Double(melFrames.count + 1)
                var y = [Float](repeating: 0, count: LSEENDDiarizer.mels)
                for m in 0..<LSEENDDiarizer.mels {
                    let v = log10(Swift.max(Double(mel[m]), 1e-10))
                    cumulative[m] += v
                    y[m] = Float(v - cumulative[m] / t) // causal cumulative mean normalization
                }
                melFrames.append(y)
            }
        }

        private func runSteps(final: Bool) async throws -> [[Float]] {
            let c = LSEENDDiarizer.context, mels = LSEENDDiarizer.mels
            var out: [[Float]] = []
            // A spliced frame t needs mel frames up to t + 7 (zeros beyond the recording when final).
            while nextSplice < melFrames.count, final || nextSplice + c < melFrames.count {
                var feat = [Float](repeating: 0, count: (2 * c + 1) * mels)
                for (j, src) in ((nextSplice - c)...(nextSplice + c)).enumerated() where src >= 0 && src < melFrames.count {
                    feat.replaceSubrange(j * mels..<(j + 1) * mels, with: melFrames[src])
                }
                if let probs = try await step(feat, ingest: 1) { out.append(probs) }
                nextSplice += LSEENDDiarizer.sub
            }
            if final {
                for _ in 0..<LSEENDDiarizer.delay {
                    if let probs = try await step([Float](repeating: 0, count: (2 * c + 1) * mels), ingest: 0) { out.append(probs) }
                }
            }
            activity += out
            return out
        }

        private func step(_ feat: [Float], ingest: Float) async throws -> [Float]? {
            let decode: Float = steps >= LSEENDDiarizer.delay ? 1 : 0
            var inputs: [String: NDArray] = ["feat": NDArray.copying(feat, shape: [1, feat.count], scalarType: .float32),
                                             "ingest": NDArray(scalars: [ingest], shape: [1]),
                                             "decode": NDArray(scalars: [decode], shape: [1])]
            for (name, array) in zip(LSEENDDiarizer.stateNames, state) { inputs[name] = array }
            let started = Timestamp.now()
            let out = try await model.runner.call("main", inputs, outputs: ["probs"] + LSEENDDiarizer.stateNames.map { "new_\($0)" })
            PerfRecorder.shared.record("live.diarization_step_ms", started.milliseconds(to: .now()))
            state = Array(out[1...])
            steps += 1
            return decode == 1 ? CoreAIRunner.floats(from: out[0]) : nil
        }
    }
}
