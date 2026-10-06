import Accelerate
import Foundation
import SorokaCore

/// RNN-T prediction network (1-layer LSTM + output linear) and joint `Linear(relu(enc + dec))` on the CPU with
/// Accelerate, replacing one Core AI call per step (~30 µs of runtime overhead each, see `GigaAMRNNTEngine`).
///
/// Weights are the fp16 values the Core AI `step_fp16` asset holds (`Tools/convert/gigaam/export_rnnt_weights.py`).
/// The math is fp32 while the asset computes in fp16, so logits differ slightly; the greedy decoder resolves near-ties
/// with the asset's own `joint` (see `GigaAMRNNTEngine.DecodeMode.hybrid`).
public struct RNNTStepMath: Sendable {
    public let hidden: Int
    public let vocab: Int
    public let blankID: Int
    let jointW: [Float]      // [vocab, hidden]
    let jointB: [Float]      // [vocab]
    /// `W_ih · embed[token] + b_ih + b_hh` for every token: the input half of the gates is a table lookup.
    let inputGates: [Float]  // [vocab, 4·hidden]
    let wHH: [Float]         // [4·hidden, hidden]
    let predW: [Float]       // [hidden, hidden]
    let predB: [Float]       // [hidden]

    /// - Parameter url: `rnnt_step_weights.f16`; its layout is read from `rnnt_step_weights.json` next to it.
    public init(url: URL) throws {
        let layoutURL = url.deletingPathExtension().appendingPathExtension("json")
        guard let layout = try JSONSerialization.jsonObject(with: Data(contentsOf: layoutURL)) as? [String: Any],
              let tensors = layout["tensors"] as? [String: [String: Any]],
              let hidden = layout["hidden"] as? Int, let vocab = layout["vocab"] as? Int,
              let blank = layout["blank_id"] as? Int else {
            throw SorokaError.invalidModel("\(layoutURL.lastPathComponent): bad layout")
        }
        let data = try Data(contentsOf: url)
        let halfs: [Float16] = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        func tensor(_ name: String, _ count: Int) throws -> [Float] {
            guard let offset = tensors[name]?["offset"] as? Int, offset + count <= halfs.count else {
                throw SorokaError.invalidModel("\(url.lastPathComponent): missing tensor \(name)")
            }
            return halfs[offset..<offset + count].map(Float.init)
        }
        let gates = 4 * hidden
        self.hidden = hidden
        self.vocab = vocab
        blankID = blank
        jointW = try tensor("joint_w", vocab * hidden)
        jointB = try tensor("joint_b", vocab)
        wHH = try tensor("w_hh", gates * hidden)
        predW = try tensor("pred_w", hidden * hidden)
        predB = try tensor("pred_b", hidden)
        let embed = try tensor("embed", vocab * hidden)
        let wIH = try tensor("w_ih", gates * hidden)
        // table[token, :] = embed[token, :] · W_ihᵀ + b  ([vocab, hidden] × [hidden, 4h])
        var table = [Float](repeating: 0, count: vocab * gates)
        let bias = try tensor("b", gates)
        for v in 0..<vocab { table.replaceSubrange(v * gates..<(v + 1) * gates, with: bias) }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(vocab), Int32(gates), Int32(hidden),
                    1, embed, Int32(hidden), wIH, Int32(hidden), 1, &table, Int32(gates))
        inputGates = table
    }

    /// LSTM state + projected prediction-network output, all rounded to fp16 like the Core AI asset's I/O.
    public struct State: Sendable {
        public var h: [Float]
        public var c: [Float]
        public var decoderOut: [Float]
    }

    public func zeroState() -> State {
        State(h: [Float](repeating: 0, count: hidden), c: [Float](repeating: 0, count: hidden),
              decoderOut: [Float](repeating: 0, count: hidden))
    }

    /// One prediction-network step (`decoder` function of the asset). Scalar `expf`/`tanhf`: a vectorized
    /// σ(x) = ½·tanh(x/2) + ½ flipped one FLEURS transcript against the Core AI path (state drift), this did not.
    public func predict(_ token: Int, _ state: State) -> State {
        let n = hidden
        var gates = Array(inputGates[token * 4 * n..<(token + 1) * 4 * n])
        cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(4 * n), Int32(n), 1, wHH, Int32(n), state.h, 1, 1, &gates, 1)
        var next = state
        // gates i, f, g, o
        for j in 0..<n {
            let i = 1 / (1 + expf(-gates[j])), f = 1 / (1 + expf(-gates[n + j]))
            let g = tanhf(gates[2 * n + j]), o = 1 / (1 + expf(-gates[3 * n + j]))
            let c = Float(Float16(f * state.c[j] + i * g))
            next.c[j] = c
            next.h[j] = Float(Float16(o * tanhf(c)))
        }
        var out = predB
        cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(n), Int32(n), 1, predW, Int32(n), next.h, 1, 1, &out, 1)
        for j in 0..<n { out[j] = Float(Float16(out[j])) }
        next.decoderOut = out
        return next
    }

    /// `logits[r, :] = W · relu(fp16(enc[r, :] + dec)) + b` for `rows` consecutive encoder frames (one sgemm).
    /// - Parameters:
    ///   - encoder: `rows × hidden` contiguous frames; `input`: `rows × hidden` scratch; `logits`: `rows × vocab`.
    public func joint(encoder: UnsafePointer<Float>, rows: Int, decoderOut: UnsafePointer<Float>,
                      input: UnsafeMutablePointer<Float>, logits: UnsafeMutablePointer<Float>) {
        let n = hidden
        for r in 0..<rows {
            let e = encoder + r * n, x = input + r * n
            for j in 0..<n { x[j] = max(0, Float(Float16(e[j] + decoderOut[j]))) }
            jointB.withUnsafeBufferPointer { (logits + r * vocab).update(from: $0.baseAddress!, count: vocab) }
        }
        if rows == 1 {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(vocab), Int32(n), 1, jointW, Int32(n), input, 1, 1, logits, 1)
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(vocab), Int32(n),
                        1, input, Int32(n), jointW, Int32(n), 1, logits, Int32(vocab))
        }
    }

    /// Best index and its margin over the second-best score (ties keep the first index, like `ParakeetEngine.argmax`).
    /// Softmax probability of `index` over `count` logits.
    static func posterior(_ p: UnsafePointer<Float>, count: Int, of index: Int) -> Float {
        var top: Float = 0
        vDSP_maxv(p, 1, &top, vDSP_Length(count))
        var sum: Float = 0
        for i in 0..<count { sum += expf(p[i] - top) }
        return expf(p[index] - top) / sum
    }

    static func top2(_ p: UnsafeMutablePointer<Float>, count: Int) -> (best: Int, margin: Float) {
        var best: Float = 0
        var index: vDSP_Length = 0
        vDSP_maxvi(p, 1, &best, &index, vDSP_Length(count))
        let i = Int(index)
        p[i] = -.infinity
        var second: Float = 0
        vDSP_maxv(p, 1, &second, vDSP_Length(count))
        p[i] = best
        return (i, best - second)
    }
}
