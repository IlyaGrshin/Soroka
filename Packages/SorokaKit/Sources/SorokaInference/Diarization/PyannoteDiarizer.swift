import Accelerate
import CoreAI
import Foundation
import SorokaCore
import SorokaMetrics

/// One diarized turn: [start, end) seconds, speaker cluster index.
public struct SpeakerTurn: Sendable, Hashable {
    public var start: Double
    public var end: Double
    public var speaker: Int
}

/// pyannote speaker-diarization-community-1 (CC-BY-4.0) on Core AI — a port of
/// `Tools/convert/diarization/reference_pipeline.py` (itself verified against the original pipeline: DER 18.86 vs 18.76 on AMI).
/// 10 s windows / 1 s step → powerset segmentation → per-(chunk, local speaker) WeSpeaker embeddings →
/// AHC + VBx (PLDA) clustering → constrained assignment → aggregation → binarization.
/// Offline (post-call). Clustering is O(n³) in the number of embeddings: fine for meetings up to ~30 min.
public final class PyannoteDiarizer: @unchecked Sendable {
    static let sampleRate = 16_000, window = 160_000, step = 16_000, localSpeakers = 3, frames = 589, classes = 7

    let segmentation: CoreAIRunner
    let embedding: CoreAIRunner
    let spec: Spec

    struct Spec {
        var frameStart: Double, frameDuration: Double, frameStep: Double
        var powerset: [[Int]]
        var minNumFrames: Int, excludeOverlap: Bool
        var threshold: Double, fa: Double, fb: Double, maxIters: Int, initSmoothing: Double, ldaDim: Int
        var fbankWindow: [Float], fbankMel: [Float] // [80 × 257]
        var mean1: [Double], lda: [Double], mean2: [Double], mu: [Double], tr: [Double], psi: [Double]
        var ldaIn: Int, ldaOut: Int
    }

    /// - Parameter directory: `Tools/convert/diarization/out/pyannote` (or its installed copy).
    /// - Parameter computeUnit: `.cpu` (default, verified); the static-shape fp16 assets may also be tried on the ANE
    ///   (outputs are then preallocated via `CoreAIRunner.run`).
    public init(directory: URL, segmentationFile: String = "pyannote_segmentation_fp16.aimodel",
                embeddingFile: String = "pyannote_embedding_fp16.aimodel", computeUnit: ComputeUnitKind = .cpu) async throws {
        spec = try Self.loadSpec(directory)
        segmentation = try await CoreAIRunner(url: directory.appending(path: segmentationFile), computeUnit: computeUnit)
        embedding = try await CoreAIRunner(url: directory.appending(path: embeddingFile), computeUnit: computeUnit)
        onCPU = computeUnit == .cpu
    }

    let onCPU: Bool

    // MARK: - One 10 s window (live labelling)

    /// Samples per analysis window (10 s at 16 kHz) and output frames per window (589 local frames).
    public static var windowSamples: Int { window }
    public static var windowFrames: Int { frames }
    public static var maxLocalSpeakers: Int { localSpeakers }
    /// Center of local frame `f`, seconds from the window start.
    public func frameCenter(_ f: Int) -> Double { spec.frameStart + Double(f) * spec.frameStep + spec.frameDuration / 2 }

    /// Segmentation of one 10 s window → binary activity [589][3] of up to 3 local speakers (powerset argmax).
    public func segmentWindow(_ chunk: [Float]) async throws -> [[Float]] {
        precondition(chunk.count == Self.window)
        let logp: [Float]
        if onCPU {
            let out = try await segmentation.call("main", ["audio": NDArray.copying(chunk, shape: [1, 1, Self.window], scalarType: .float32)],
                                                  outputs: ["log_probs"])[0]
            logp = CoreAIRunner.floats(from: out)
        } else {
            logp = try await segmentation.run(inputs: ["audio": (chunk, [1, 1, Self.window])], output: "log_probs").values
        }
        return (0..<Self.frames).map { f in
            var best = 0
            for k in 1..<Self.classes where logp[f * Self.classes + k] > logp[f * Self.classes + best] { best = k }
            var row = [Float](repeating: 0, count: Self.localSpeakers)
            for member in spec.powerset[best] { row[member] = 1 }
            return row
        }
    }

    /// WeSpeaker embeddings (256-d, not normalized) of the window under up to 3 frame masks [k][589]; nil for an
    /// empty mask or a NaN result.
    public func embedWindow(_ chunk: [Float], masks: [[Float]]) async throws -> [[Float]?] {
        precondition(chunk.count == Self.window && masks.count <= Self.localSpeakers)
        var flat = [Float](repeating: 0, count: Self.localSpeakers * Self.frames)
        for (k, m) in masks.enumerated() { flat.replaceSubrange(k * Self.frames..<(k + 1) * Self.frames, with: m) }
        let fbank = kaldiFbank(chunk)
        let e: [Float]
        if onCPU {
            let out = try await embedding.call("main", ["fbank": NDArray.copying(fbank, shape: [1, 998, 80], scalarType: .float32),
                                                        "masks": NDArray.copying(flat, shape: [1, Self.localSpeakers, Self.frames], scalarType: .float32)],
                                               outputs: ["embeddings"])[0]
            e = CoreAIRunner.floats(from: out)
        } else {
            e = try await embedding.run(inputs: ["fbank": (fbank, [1, 998, 80]), "masks": (flat, [1, Self.localSpeakers, Self.frames])],
                                        output: "embeddings").values
        }
        return masks.indices.map { k in
            guard masks[k].contains(where: { $0 > 0 }) else { return nil }
            let v = Array(e[k * 256..<(k + 1) * 256])
            return v.contains(where: { $0.isNaN }) ? nil : v
        }
    }

    // MARK: - Pipeline

    public func diarize(_ audio: [Float]) async throws -> [SpeakerTurn] {
        let start = Timestamp.now()
        let starts = Self.chunkStarts(audio.count)
        let startsSeconds = starts.map { Double($0) / Double(Self.sampleRate) }
        let C = starts.count
        let S = Self.localSpeakers, F = Self.frames

        let segStart = Timestamp.now()
        // 1. Segmentation → binary [C][F][S]
        var binary = [[[Float]]](repeating: [[Float]](repeating: [Float](repeating: 0, count: S), count: F), count: C)
        for (c, s) in starts.enumerated() {
            let chunk = Self.chunk(audio, s)
            let out = try await segmentation.call("main", ["audio": NDArray.copying(chunk, shape: [1, 1, Self.window], scalarType: .float32)],
                                                  outputs: ["log_probs"])[0]
            let logp = CoreAIRunner.floats(from: out) // [1, F, 7]
            for f in 0..<F {
                var best = 0
                for k in 1..<Self.classes where logp[f * Self.classes + k] > logp[f * Self.classes + best] { best = k }
                for member in spec.powerset[best] { binary[c][f][member] = 1 }
            }
        }

        PerfRecorder.shared.record("diarization.segmentation_ms", segStart.milliseconds(to: .now()))
        // 2. Speaker count per output frame
        let countScores = binary.map { chunk in chunk.map { [$0.reduce(0, +)] } }
        let count = aggregate(countScores, startsSeconds, skipAverage: false).map { Int($0[0].rounded(.toNearestOrEven)) }

        let embStart = Timestamp.now()
        var fbankMs = 0.0
        // 3. Embeddings, one call per chunk (3 local speakers)
        var embeddings = [[[Double]?]](repeating: [[Double]?](repeating: nil, count: S), count: C)
        for (c, s) in starts.enumerated() {
            var masks = [Float](repeating: 0, count: S * F)
            for k in 0..<S {
                var clean = [Float](repeating: 0, count: F)
                for f in 0..<F where binary[c][f].reduce(0, +) < 2 { clean[f] = binary[c][f][k] }
                let useClean = spec.excludeOverlap && clean.reduce(0, +) > Float(spec.minNumFrames)
                for f in 0..<F { masks[k * F + f] = useClean ? clean[f] : binary[c][f][k] }
            }
            let fbankStart = Timestamp.now()
            let fbank = kaldiFbank(Self.chunk(audio, s))
            fbankMs += fbankStart.milliseconds(to: .now())
            let out = try await embedding.call("main", ["fbank": NDArray.copying(fbank, shape: [1, 998, 80], scalarType: .float32),
                                                        "masks": NDArray.copying(masks, shape: [1, S, F], scalarType: .float32)],
                                               outputs: ["embeddings"])[0]
            let e = CoreAIRunner.floats(from: out)
            for k in 0..<S {
                let v = (0..<256).map { Double(e[k * 256 + $0]) }
                embeddings[c][k] = v.contains(where: { $0.isNaN }) ? nil : v
            }
        }

        PerfRecorder.shared.record("diarization.fbank_ms", fbankMs)
        PerfRecorder.shared.record("diarization.embedding_ms", embStart.milliseconds(to: .now()) - fbankMs)
        let clusterStart = Timestamp.now()
        // 4. Clustering + assignment
        var hard = cluster(embeddings, binary)
        for c in 0..<C {
            for k in 0..<S where (0..<F).allSatisfy({ binary[c][$0][k] == 0 }) { hard[c][k] = -2 }
        }

        PerfRecorder.shared.record("diarization.clustering_ms", clusterStart.milliseconds(to: .now()))
        // 5. Reconstruction + binarization
        let turns = binarize(reconstruct(binary, hard, count, startsSeconds))
        PerfRecorder.shared.record("diarization.ms_per_audio_s",
                                   start.milliseconds(to: .now()) / max(Double(audio.count) / Double(Self.sampleRate), 1e-3))
        return turns
    }

    static func chunkStarts(_ n: Int) -> [Int] {
        let full = n >= window ? (n - window) / step + 1 : 0
        var starts = (0..<full).map { $0 * step }
        if n < window || (n - window) % step > 0 { starts.append(full * step) }
        return starts
    }

    static func chunk(_ audio: [Float], _ start: Int) -> [Float] {
        let end = min(start + window, audio.count)
        var c = start < end ? Array(audio[start..<end]) : []
        if c.count < window { c += [Float](repeating: 0, count: window - c.count) }
        return c
    }

    /// pyannote Inference.aggregate (hamming=False, warm_up=0). scores [C][F][K], NaN = not contributing.
    func aggregate(_ scores: [[[Float]]], _ starts: [Double], skipAverage: Bool) -> [[Float]] {
        let K = scores.first?.first?.count ?? 0
        let closest = { (t: Double) in Int(((t - 0.5 * self.spec.frameDuration) / self.spec.frameStep).rounded(.toNearestOrEven)) }
        let numFrames = closest((starts.last ?? 0) + 10 + 0.5 * spec.frameDuration) + 1
        var out = [[Float]](repeating: [Float](repeating: 0, count: K), count: numFrames)
        var count = out
        var seen = out
        for (c, chunk) in scores.enumerated() {
            let f0 = closest(starts[c] + 0.5 * spec.frameDuration)
            for (f, row) in chunk.enumerated() where f0 + f < numFrames && f0 + f >= 0 {
                for k in 0..<K {
                    let v = row[k]
                    guard !v.isNaN else { continue }
                    out[f0 + f][k] += v
                    count[f0 + f][k] += 1
                    seen[f0 + f][k] = 1
                }
            }
        }
        for t in 0..<numFrames {
            for k in 0..<K {
                if seen[t][k] == 0 { out[t][k] = 0 } else if !skipAverage { out[t][k] /= max(count[t][k], 1e-12) }
            }
        }
        return out
    }

    // MARK: - Kaldi fbank (torchaudio.compliance.kaldi.fbank: 80 bins, 25/10 ms, hamming, dither 0, no energy)

    func kaldiFbank(_ chunk: [Float]) -> [Float] {
        let n = 1 + (chunk.count - 400) / 160
        var out = [Float](repeating: 0, count: n * 80)
        guard let dft = try? vDSP.DiscreteFourierTransform(previous: nil, count: 512, direction: .forward,
                                                            transformType: .complexComplex, ofType: Float.self) else { return out }
        let zeros = [Float](repeating: 0, count: 512)
        var frame = zeros, re = zeros, im = zeros
        var x = [Float](repeating: 0, count: 400)
        var shifted = [Float](repeating: 0, count: 400)
        var power = [Float](repeating: 0, count: 257)
        var mel = [Float](repeating: 0, count: 80)
        var scaled = chunk
        vDSP.multiply(32768, chunk, result: &scaled)
        for t in 0..<n {
            scaled.withUnsafeBufferPointer { s in
                x.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: s.baseAddress! + t * 160, count: 400) }
            }
            vDSP.add(-vDSP.mean(x), x, result: &x)                      // remove DC offset
            shifted[0] = x[0]                                           // pre-emphasis: first sample uses itself
            shifted.withUnsafeMutableBufferPointer { d in
                x.withUnsafeBufferPointer { d.baseAddress!.advanced(by: 1).update(from: $0.baseAddress!, count: 399) }
            }
            vDSP.add(multiplication: (shifted, -0.97), x, result: &x)
            frame.withUnsafeMutableBufferPointer { f in
                vDSP.multiply(x, spec.fbankWindow, result: &f[0..<400])
            }
            dft.transform(inputReal: frame, inputImaginary: zeros, outputReal: &re, outputImaginary: &im)
            for k in 0..<257 { power[k] = re[k] * re[k] + im[k] * im[k] }
            vDSP_mmul(spec.fbankMel, 1, power, 1, &mel, 1, 80, 1, 257)
            for m in 0..<80 { out[t * 80 + m] = log(Swift.max(mel[m], 1.1920928955078125e-07)) }
        }
        return out
    }

    // MARK: - Clustering

    func cluster(_ embeddings: [[[Double]?]], _ binary: [[[Float]]]) -> [[Int]] {
        let C = embeddings.count, S = Self.localSpeakers, F = Self.frames
        var trainIndex: [(Int, Int)] = []
        for c in 0..<C {
            for k in 0..<S {
                var clean: Float = 0
                for f in 0..<F where binary[c][f].reduce(0, +) == 1 { clean += binary[c][f][k] }
                if clean >= 0.2 * Float(F), embeddings[c][k] != nil { trainIndex.append((c, k)) }
            }
        }
        if trainIndex.count < 2 { return [[Int]](repeating: [Int](repeating: 0, count: S), count: C) }
        let train = trainIndex.map { embeddings[$0.0][$0.1]! }
        let ahc = Self.centroidLinkage(train.map(Self.l2n), threshold: spec.threshold)
        let fea = train.map(pldaTransform)
        let K = (ahc.max() ?? 0) + 1
        var q = ahc.map { label -> [Double] in
            let row = (0..<K).map { exp(($0 == label ? 1.0 : 0.0) * spec.initSmoothing) }
            let sum = row.reduce(0, +)
            return row.map { $0 / sum }
        }
        let (gamma, pi) = Self.vbx(fea, phi: Array(spec.psi.prefix(spec.ldaDim)), fa: spec.fa, fb: spec.fb, gamma: &q, maxIters: spec.maxIters)
        let kept = pi.indices.filter { pi[$0] > 1e-7 }
        let centroids: [[Double]] = kept.map { j in
            var c = [Double](repeating: 0, count: 256)
            var w = 0.0
            for (i, e) in train.enumerated() {
                w += gamma[i][j]
                for d in 0..<256 { c[d] += gamma[i][j] * e[d] }
            }
            return c.map { $0 / w }
        }
        let normalized = centroids.map(Self.l2n)
        var soft = [[[Double]]](repeating: [[Double]](repeating: [Double](repeating: .nan, count: kept.count), count: S), count: C)
        var minSoft = Double.infinity
        for c in 0..<C {
            for k in 0..<S {
                guard let e = embeddings[c][k] else { continue }
                let en = Self.l2n(e)
                for j in 0..<kept.count {
                    let cos = zip(en, normalized[j]).reduce(0) { $0 + $1.0 * $1.1 }
                    soft[c][k][j] = 1 + cos
                    minSoft = min(minSoft, 1 + cos)
                }
            }
        }
        var hard = [[Int]](repeating: [Int](repeating: -2, count: S), count: C)
        for c in 0..<C {
            for k in 0..<S {
                let inactive = (0..<F).allSatisfy { binary[c][$0][k] == 0 }
                for j in 0..<kept.count where inactive || soft[c][k][j].isNaN {
                    soft[c][k][j] = inactive ? minSoft - 1 : minSoft
                }
            }
            for (s, k) in Self.bestAssignment(soft[c]) { hard[c][s] = k }
        }
        return hard
    }

    func pldaTransform(_ x: [Double]) -> [Double] {
        let inDim = spec.ldaIn, outDim = spec.ldaOut
        let x1 = Self.l2n(zip(x, spec.mean1).map { $0 - $1 }).map { $0 * Double(inDim).squareRoot() }
        var x2 = [Double](repeating: 0, count: outDim)
        for i in 0..<inDim { for j in 0..<outDim { x2[j] += x1[i] * spec.lda[i * outDim + j] } }
        let x3 = Self.l2n(zip(x2, spec.mean2).map { $0 - $1 }).map { $0 * Double(outDim).squareRoot() }
        let centered = zip(x3, spec.mu).map { $0 - $1 }
        // (x3 − mu) @ trᵀ, first lda_dim components
        return (0..<spec.ldaDim).map { r in (0..<outDim).reduce(0) { $0 + centered[$1] * spec.tr[r * outDim + $1] } }
    }

    static func l2n(_ x: [Double]) -> [Double] {
        let n = x.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return n > 0 ? x.map { $0 / n } : x
    }

    /// scipy linkage(method="centroid") + fcluster(t, "distance"); labels in order of first appearance.
    static func centroidLinkage(_ x: [[Double]], threshold t: Double) -> [Int] {
        let n = x.count
        var d = [Double](repeating: .infinity, count: n * n)
        for i in 0..<n { for j in (i + 1)..<n {
            let v = zip(x[i], x[j]).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
            d[i * n + j] = v; d[j * n + i] = v
        } }
        var size = [Double](repeating: 1, count: n)
        var alive = [Bool](repeating: true, count: n)
        var nodeMax = [Double](repeating: 0, count: n)
        var parent = Array(0..<n)
        func find(_ i: Int) -> Int {
            var i = i
            while parent[i] != i { parent[i] = parent[parent[i]]; i = parent[i] }
            return i
        }
        // Row minima cache: only rows whose nearest neighbour changed are rescanned (≈ O(n²) instead of O(n³)).
        var rowMin = [Double](repeating: .infinity, count: n)
        var rowArg = [Int](repeating: -1, count: n)
        func rescan(_ r: Int) {
            var m = Double.infinity, a = -1
            for k in 0..<n where d[r * n + k] < m { m = d[r * n + k]; a = k }
            rowMin[r] = m; rowArg[r] = a
        }
        for r in 0..<n { rescan(r) }
        for _ in 0..<(n - 1) {
            var i = -1
            var bestValue = Double.infinity
            for r in 0..<n where alive[r] && rowMin[r] < bestValue { bestValue = rowMin[r]; i = r }
            guard i >= 0 else { break }
            var j = rowArg[i]
            // Tie-break like np.argmin on the full matrix: smallest flat index (i·n + j).
            if j < i, d[j * n + i] == bestValue { swap(&i, &j) }
            let dij = d[i * n + j]
            let h = max(dij, 0).squareRoot()
            let hmax = max(h, nodeMax[i], nodeMax[j])
            if hmax <= t { parent[find(j)] = find(i) }
            let ni = size[i], nj = size[j]
            for k in 0..<n {
                var v = (ni * d[i * n + k] + nj * d[j * n + k]) / (ni + nj) - ni * nj * dij / ((ni + nj) * (ni + nj))
                if !alive[k] { v = .infinity }
                d[i * n + k] = v; d[k * n + i] = v
            }
            d[i * n + i] = .infinity
            for k in 0..<n { d[j * n + k] = .infinity; d[k * n + j] = .infinity }
            alive[j] = false
            rowMin[j] = .infinity
            size[i] = ni + nj
            nodeMax[i] = hmax
            rescan(i)
            for k in 0..<n where alive[k] && k != i {
                if rowArg[k] == i || rowArg[k] == j { rescan(k) }
                else if d[k * n + i] < rowMin[k] || (d[k * n + i] == rowMin[k] && i < rowArg[k]) { rowMin[k] = d[k * n + i]; rowArg[k] = i }
            }
        }
        let roots = (0..<n).map(find)
        let unique = Array(Set(roots)).sorted()
        return roots.map { unique.firstIndex(of: $0)! }
    }

    /// pyannote.audio.utils.vbx.VBx (GMM variant).
    static func vbx(_ x: [[Double]], phi: [Double], fa: Double, fb: Double, gamma: inout [[Double]], maxIters: Int,
                    epsilon: Double = 1e-4) -> ([[Double]], [Double]) {
        let n = x.count, D = phi.count, K = gamma.first?.count ?? 0
        var pi = [Double](repeating: 1 / Double(K), count: K)
        let g = x.map { -0.5 * ($0.reduce(0) { $0 + $1 * $1 } + Double(D) * log(2 * Double.pi)) }
        let v = phi.map { $0.squareRoot() }
        let rho = x.map { row in zip(row, v).map { $0 * $1 } }
        var elboPrev = 0.0
        for iteration in 0..<maxIters {
            let gsum = (0..<K).map { k in gamma.reduce(0) { $0 + $1[k] } }
            let invL = (0..<K).map { k in phi.map { 1 / (1 + fa / fb * gsum[k] * $0) } } // [K][D]
            var alpha = [[Double]](repeating: [Double](repeating: 0, count: D), count: K)
            for k in 0..<K { for i in 0..<n where gamma[i][k] != 0 { for d in 0..<D { alpha[k][d] += gamma[i][k] * rho[i][d] } } }
            for k in 0..<K { for d in 0..<D { alpha[k][d] *= fa / fb * invL[k][d] } }
            let penalty = (0..<K).map { k in (0..<D).reduce(0) { $0 + (invL[k][$1] + alpha[k][$1] * alpha[k][$1]) * phi[$1] } }
            let lpi = pi.map { log($0 + 1e-8) }
            var logPx = [Double](repeating: 0, count: n)
            for i in 0..<n {
                var row = (0..<K).map { k in
                    fa * ((0..<D).reduce(0) { $0 + rho[i][$1] * alpha[k][$1] } - 0.5 * penalty[k] + g[i]) + lpi[k]
                }
                let m = row.max() ?? 0
                let lse = m + log(row.reduce(0) { $0 + exp($1 - m) })
                logPx[i] = lse
                for k in 0..<K { row[k] = exp(row[k] - lse) }
                gamma[i] = row
            }
            let total = (0..<K).map { k in gamma.reduce(0) { $0 + $1[k] } }
            let sum = total.reduce(0, +)
            pi = total.map { $0 / sum }
            var elbo = logPx.reduce(0, +)
            for k in 0..<K { for d in 0..<D { elbo += fb * 0.5 * (log(invL[k][d]) - invL[k][d] - alpha[k][d] * alpha[k][d] + 1) } }
            if iteration > 0 && elbo - elboPrev < epsilon { break }
            elboPrev = elbo
        }
        return (gamma, pi)
    }

    /// Max-weight matching of local speakers (rows) to clusters (columns) — brute force (≤ 3 rows).
    static func bestAssignment(_ score: [[Double]]) -> [(Int, Int)] {
        let R = score.count, K = score.first?.count ?? 0
        var best = -Double.infinity
        var pairs: [(Int, Int)] = []
        func permutations(_ n: Int, _ r: Int) -> [[Int]] {
            if r == 0 { return [[]] }
            return permutations(n, r - 1).flatMap { p in (0..<n).filter { !p.contains($0) }.map { p + [$0] } }
        }
        if K >= R {
            for cols in permutations(K, R) {
                let s = cols.enumerated().reduce(0) { $0 + score[$1.offset][$1.element] }
                if s > best { best = s; pairs = cols.enumerated().map { ($0.offset, $0.element) } }
            }
        } else {
            for rows in permutations(R, K) {
                let s = rows.enumerated().reduce(0) { $0 + score[$1.element][$1.offset] }
                if s > best { best = s; pairs = rows.enumerated().map { ($0.element, $0.offset) }.sorted { $0.0 < $1.0 } }
            }
        }
        return pairs
    }

    // MARK: - Reconstruction

    func reconstruct(_ binary: [[[Float]]], _ hard: [[Int]], _ count: [Int], _ starts: [Double]) -> [[Float]] {
        let K = (hard.flatMap { $0 }.max() ?? -1) + 1
        guard K > 0 else { return [] }
        let clustered: [[[Float]]] = binary.enumerated().map { c, chunk in
            chunk.map { row in
                (0..<K).map { k in
                    let members = (0..<Self.localSpeakers).filter { hard[c][$0] == k }
                    return members.isEmpty ? .nan : members.map { row[$0] }.max()!
                }
            }
        }
        var activity = aggregate(clustered, starts, skipAverage: true)
        let maxCount = count.max() ?? 0
        if K < maxCount { activity = activity.map { $0 + [Float](repeating: 0, count: maxCount - K) } }
        let n = min(activity.count, count.count)
        var out = [[Float]](repeating: [Float](repeating: 0, count: activity.first?.count ?? 0), count: n)
        for t in 0..<n {
            let order = activity[t].indices.sorted { activity[t][$0] > activity[t][$1] }
            for k in order.prefix(count[t]) { out[t][k] = 1 }
        }
        return out
    }

    func binarize(_ discrete: [[Float]]) -> [SpeakerTurn] {
        guard let K = discrete.first?.count else { return [] }
        let ts = discrete.indices.map { spec.frameStart + Double($0) * spec.frameStep + spec.frameDuration / 2 }
        var turns: [SpeakerTurn] = []
        for k in 0..<K {
            var start = ts[0]
            var on = discrete[0][k] > 0.5
            for t in 1..<discrete.count {
                let v = discrete[t][k]
                if on && v < 0.5 { turns.append(SpeakerTurn(start: start, end: ts[t], speaker: k)); on = false }
                else if !on && v > 0.5 { start = ts[t]; on = true }
            }
            if on { turns.append(SpeakerTurn(start: start, end: ts[ts.count - 1], speaker: k)) }
        }
        return turns.sorted { $0.start < $1.start }
    }

    // MARK: - Spec loading

    static func loadSpec(_ dir: URL) throws -> Spec {
        let p = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appending(path: "pipeline.json"))) as! [String: Any]
        let models = p["models"] as! [String: Any]
        let frames = (models["segmentation"] as! [String: Any])["frames"] as! [String: Any]
        let seg = p["segmentation_stage"] as! [String: Any]
        let emb = p["embedding_stage"] as! [String: Any]
        let c = (p["clustering"] as! [String: Any])["params"] as! [String: Any]
        func f32(_ name: String) throws -> [Float] {
            try Data(contentsOf: dir.appending(path: name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        func f64(_ name: String) throws -> [Double] {
            try Data(contentsOf: dir.appending(path: name)).withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
        }
        let mean1 = try f64("plda_mean1.f64"), mean2 = try f64("plda_mean2.f64")
        return Spec(
            frameStart: frames["start"] as! Double, frameDuration: frames["duration"] as! Double,
            frameStep: frames["step"] as! Double, powerset: seg["powerset_classes"] as! [[Int]],
            minNumFrames: emb["min_num_frames"] as! Int, excludeOverlap: emb["embedding_exclude_overlap"] as! Bool,
            threshold: c["threshold"] as! Double, fa: c["Fa"] as! Double, fb: c["Fb"] as! Double,
            maxIters: c["maxIters"] as! Int, initSmoothing: c["init_smoothing"] as! Double, ldaDim: c["lda_dimension"] as! Int,
            fbankWindow: try f32("fbank_window.f32"), fbankMel: try f32("fbank_mel_filters.f32"),
            mean1: mean1, lda: try f64("plda_lda.f64"), mean2: mean2, mu: try f64("plda_mu.f64"),
            tr: try f64("plda_tr.f64"), psi: try f64("plda_psi.f64"), ldaIn: mean1.count, ldaOut: mean2.count)
    }
}
