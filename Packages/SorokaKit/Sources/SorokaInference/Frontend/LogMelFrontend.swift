import Accelerate
import Synchronization
import Foundation
import SorokaCore

/// Front-end parameters exported next to each model (`frontend.json`) so Swift reproduces
/// the training-time feature extraction exactly.
public struct FrontendConfig: Sendable, Codable, Equatable {
    public var sampleRate: Int
    public var nFFT: Int
    public var winLength: Int
    public var hopLength: Int
    public var nMels: Int
    /// `hann` (periodic) or `hann_symmetric`.
    public var window: String
    /// torch.stft `center=True` pads by nFFT/2 on each side.
    public var center: Bool
    /// `reflect`, `constant` (zeros).
    public var padMode: String
    /// 1 = magnitude, 2 = power.
    public var power: Double
    /// `ln` or `log10`.
    public var logType: String
    public var logClampMin: Float
    public var logOffset: Float
    /// Optional per-utterance normalization: `none` or `per_feature`.
    public var normalize: String
    /// y[n] = x[n] - k·x[n-1], applied before centering (NeMo models).
    public var preemphasis: Float? = nil
    /// Keep only the first N / hop frames (NeMo drops the trailing STFT frame before normalization).
    public var validFramesOnly = false

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate", nFFT = "n_fft", winLength = "win_length", hopLength = "hop_length"
        case nMels = "n_mels", window, center, padMode = "pad_mode", power, logType = "log_type"
        case logClampMin = "log_clamp_min", logOffset = "log_offset", normalize, preemphasis
        case validFramesOnly = "valid_frames_only"
    }

    public init(sampleRate: Int, nFFT: Int, winLength: Int, hopLength: Int, nMels: Int, window: String, center: Bool,
                padMode: String, power: Double, logType: String, logClampMin: Float, logOffset: Float, normalize: String,
                preemphasis: Float? = nil, validFramesOnly: Bool = false) {
        self.sampleRate = sampleRate; self.nFFT = nFFT; self.winLength = winLength; self.hopLength = hopLength
        self.nMels = nMels; self.window = window; self.center = center; self.padMode = padMode; self.power = power
        self.logType = logType; self.logClampMin = logClampMin; self.logOffset = logOffset; self.normalize = normalize
        self.preemphasis = preemphasis; self.validFramesOnly = validFramesOnly
    }

    /// Whisper log-mel (also Smart Turn's encoder): n_fft 400, hop 160, reflect-centered periodic Hann, log10;
    /// `validFramesOnly` drops the trailing STFT frame (30 s → 3000 frames). Finish with `LogMelFrontend.whisperScale`.
    static func whisper(nMels: Int) -> FrontendConfig {
        FrontendConfig(sampleRate: 16_000, nFFT: 400, winLength: 400, hopLength: 160, nMels: nMels,
                       window: "hann", center: true, padMode: "reflect", power: 2, logType: "log10",
                       logClampMin: 1e-10, logOffset: 0, normalize: "none", validFramesOnly: true)
    }
}

/// Log-mel spectrogram on the CPU with vDSP. ~0.2 ms per second of audio on M4.
public final class LogMelFrontend: Sendable {
    public let config: FrontendConfig
    /// Row-major [nMels, nFFT/2 + 1].
    private let filters: [Float]
    private let window: [Float]
    private let bins: Int

    /// - Parameter window: explicit analysis window (length nFFT), e.g. exported bf16-rounded Hann; computed if nil.
    public init(config: FrontendConfig, filters: [Float], window customWindow: [Float]? = nil) throws {
        let bins = config.nFFT / 2 + 1
        guard filters.count == config.nMels * bins else {
            throw SorokaError.invalidModel("mel filters: expected \(config.nMels * bins) values, got \(filters.count)")
        }
        self.config = config
        self.filters = filters
        self.bins = bins
        if let customWindow {
            guard customWindow.count == config.nFFT || customWindow.count == config.winLength else {
                throw SorokaError.invalidModel("window: expected \(config.nFFT) or \(config.winLength) values, got \(customWindow.count)")
            }
            // A win_length window is zero-padded to n_fft, centered (torch.stft semantics).
            var padded = [Float](repeating: 0, count: config.nFFT)
            let start = (config.nFFT - customWindow.count) / 2
            padded.replaceSubrange(start..<start + customWindow.count, with: customWindow)
            self.window = padded
        } else {
            let n = config.winLength
            let denom = Float(config.window == "hann_symmetric" ? n - 1 : n)
            var w = [Float](repeating: 0, count: config.nFFT)
            let offset = (config.nFFT - n) / 2
            for i in 0..<n { w[offset + i] = 0.5 - 0.5 * cos(2 * .pi * Float(i) / denom) }
            self.window = w
        }
    }

    static func readFloats(_ url: URL) throws -> [Float] {
        try Data(contentsOf: url).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    public convenience init(directory: URL) throws {
        let config = try JSONDecoder().decode(FrontendConfig.self, from: Data(contentsOf: directory.appending(path: "frontend.json")))
        let filters = try Self.readFloats(directory.appending(path: "mel_filters.f32"))
        try self.init(config: config, filters: filters)
    }

    public func frameCount(samples: Int) -> Int {
        if config.validFramesOnly { return samples / config.hopLength }
        let padded = config.center ? samples + config.nFFT : samples
        return padded < config.nFFT ? 0 : 1 + (padded - config.nFFT) / config.hopLength
    }

    /// Returns features laid out [nMels, frames] (row-major) and the frame count.
    public func features(_ samples: [Float]) -> (values: [Float], frames: Int) {
        var input = samples
        if let k = config.preemphasis, input.count > 1 {
            for n in stride(from: input.count - 1, to: 0, by: -1) { input[n] -= k * samples[n - 1] }
        }
        let signal = config.center ? pad(input) : input
        let frames = frameCount(samples: samples.count)
        guard frames > 0 else { return ([], 0) }
        let nFFT = config.nFFT

        // Power spectrum for all frames: vDSP DFT for supported sizes (f·2ⁿ, f ∈ {1,3,5,15}),
        // otherwise one BLAS matmul against a cos/sin basis (e.g. Whisper's n_fft = 400).
        var power = [Float](repeating: 0, count: frames * bins)
        if let dft = try? vDSP.DiscreteFourierTransform(previous: nil, count: nFFT, direction: .forward,
                                                         transformType: .complexComplex, ofType: Float.self) {
            var real = [Float](repeating: 0, count: nFFT)
            let imag = [Float](repeating: 0, count: nFFT)
            var outReal = [Float](repeating: 0, count: nFFT)
            var outImag = [Float](repeating: 0, count: nFFT)
            for t in 0..<frames {
                let start = t * config.hopLength
                signal.withUnsafeBufferPointer { s in
                    vDSP.multiply(UnsafeBufferPointer(rebasing: s[start..<start + nFFT]), window, result: &real)
                }
                dft.transform(inputReal: real, inputImaginary: imag, outputReal: &outReal, outputImaginary: &outImag)
                for k in 0..<bins { power[t * bins + k] = outReal[k] * outReal[k] + outImag[k] * outImag[k] }
            }
        } else {
            var windowed = [Float](repeating: 0, count: frames * nFFT)
            signal.withUnsafeBufferPointer { s in
                for t in 0..<frames {
                    let start = t * config.hopLength
                    windowed.withUnsafeMutableBufferPointer { w in
                        vDSP_vmul(s.baseAddress! + start, 1, window, 1, w.baseAddress! + t * nFFT, 1, vDSP_Length(nFFT))
                    }
                }
            }
            let (cosBasis, sinBasis) = Self.dftBasis(nFFT: nFFT, bins: bins)
            var re = [Float](repeating: 0, count: frames * bins)
            var im = [Float](repeating: 0, count: frames * bins)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(frames), Int32(bins), Int32(nFFT),
                        1, windowed, Int32(nFFT), cosBasis, Int32(bins), 0, &re, Int32(bins))
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(frames), Int32(bins), Int32(nFFT),
                        1, windowed, Int32(nFFT), sinBasis, Int32(bins), 0, &im, Int32(bins))
            vDSP.multiply(re, re, result: &re)
            vDSP.multiply(im, im, result: &im)
            vDSP.add(re, im, result: &power)
        }
        if config.power != 2 { power = power.map { $0.squareRoot() } }

        // mel [nMels, frames] = filters [nMels × bins] · powerᵀ [bins × frames]
        var mel = [Float](repeating: 0, count: config.nMels * frames)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(config.nMels), Int32(frames), Int32(bins),
                    1, filters, Int32(bins), power, Int32(bins), 0, &mel, Int32(frames))
        let useLog10 = config.logType == "log10"
        for i in mel.indices {
            let v = Swift.max(mel[i], config.logClampMin) + config.logOffset
            mel[i] = useLog10 ? log10(v) : log(v)
        }
        if config.normalize == "per_feature", frames > 1 { normalizePerFeature(&mel, frames: frames) }
        return (mel, frames)
    }

    /// Whisper's log-mel post-processing: dynamic range clamp (max − 8), then (x + 4) / 4.
    static func whisperScale(_ values: inout [Float]) {
        let floor = (values.max() ?? 0) - 8
        for i in values.indices { values[i] = (Swift.max(values[i], floor) + 4) / 4 }
    }

    /// Features [rows, columns] (row-major) → [rows, width]: the first `min(columns, width)` columns of each row,
    /// zero-padded (static-shape encoder inputs).
    static func zeroPadded(_ features: [Float], rows: Int, columns: Int, width: Int) -> [Float] {
        let copied = min(columns, width)
        var out = [Float](repeating: 0, count: rows * width)
        for m in 0..<rows {
            out.replaceSubrange(m * width..<m * width + copied, with: features[m * columns..<m * columns + copied])
        }
        return out
    }

    /// Real-input DFT basis [nFFT, bins] (row-major), cached per size.
    static func dftBasis(nFFT: Int, bins: Int) -> (cos: [Float], sin: [Float]) {
        basisCache.withLock { cache in
            if let hit = cache[nFFT] { return hit }
            var c = [Float](repeating: 0, count: nFFT * bins)
            var s = c
            for n in 0..<nFFT {
                for k in 0..<bins {
                    let angle = 2 * Double.pi * Double(n * k % nFFT) / Double(nFFT)
                    c[n * bins + k] = Float(cos(angle))
                    s[n * bins + k] = Float(-sin(angle))
                }
            }
            cache[nFFT] = (c, s)
            return (c, s)
        }
    }

    private static let basisCache = Mutex<[Int: (cos: [Float], sin: [Float])]>([:])

    private func pad(_ samples: [Float]) -> [Float] {
        let p = config.nFFT / 2
        guard config.padMode == "reflect", samples.count > p else {
            return [Float](repeating: 0, count: p) + samples + [Float](repeating: 0, count: p)
        }
        let head = samples[1...p].reversed()
        let tail = samples[(samples.count - p - 1)..<(samples.count - 1)].reversed()
        return Array(head) + samples + Array(tail)
    }

    private func normalizePerFeature(_ x: inout [Float], frames: Int) {
        for m in 0..<config.nMels {
            let range = m * frames..<(m + 1) * frames
            let row = Array(x[range])
            let mean = vDSP.mean(row)
            let centered = vDSP.add(-mean, row)
            let std = (vDSP.sumOfSquares(centered) / Float(max(frames - 1, 1))).squareRoot() + 1e-5
            x.replaceSubrange(range, with: vDSP.divide(centered, std))
        }
    }
}
