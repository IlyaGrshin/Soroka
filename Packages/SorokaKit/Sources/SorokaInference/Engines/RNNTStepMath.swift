import Accelerate
import Foundation
import SorokaCore

/// RNN-T joint `Linear(relu(enc + dec))` on the CPU with Accelerate, replacing one model `joint` call per encoder frame
/// (each Core ML step `prediction` costs tens of µs, `soroka-bench step-profile`); the prediction network (LSTM) stays
/// in the model.
///
/// Weights are the fp16 values the `step_fp16` asset holds (`Tools/convert/gigaam/export_rnnt_weights.py`).
/// The math is fp32 while the asset computes in fp16, so logits differ slightly; the greedy decoder resolves near-ties
/// with the asset's own `joint` (see `GigaAMRNNTEngine.DecodeMode.hybrid`).
public struct RNNTStepMath: Sendable {
    public let hidden: Int
    public let vocab: Int
    public let blankID: Int
    let jointW: [Float]      // [vocab, hidden]
    let jointB: [Float]      // [vocab]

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
        self.hidden = hidden
        self.vocab = vocab
        blankID = blank
        jointW = try tensor("joint_w", vocab * hidden)
        jointB = try tensor("joint_b", vocab)
    }

    /// `logits = W · relu(fp16(enc + dec)) + b` for one encoder frame (one sgemv).
    /// - Parameters:
    ///   - encoder: `hidden` frame values; `input`: `hidden` scratch; `logits`: `vocab` values.
    public func joint(encoder: UnsafePointer<Float>, decoderOut: UnsafePointer<Float>,
                      input: UnsafeMutablePointer<Float>, logits: UnsafeMutablePointer<Float>) {
        let n = hidden
        for j in 0..<n { input[j] = max(0, Float(Float16(encoder[j] + decoderOut[j]))) }
        jointB.withUnsafeBufferPointer { logits.update(from: $0.baseAddress!, count: vocab) }
        cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(vocab), Int32(n), 1, jointW, Int32(n), input, 1, 1, logits, 1)
    }

    /// Softmax probability of `index` over `count` logits.
    static func posterior(_ p: UnsafePointer<Float>, count: Int, of index: Int) -> Float {
        var top: Float = 0
        vDSP_maxv(p, 1, &top, vDSP_Length(count))
        var sum: Float = 0
        for i in 0..<count { sum += expf(p[i] - top) }
        return expf(p[index] - top) / sum
    }

    /// Best index and its margin over the second-best score (ties keep the first index, like
    /// `GigaAMRNNTEngine.argmax`).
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
