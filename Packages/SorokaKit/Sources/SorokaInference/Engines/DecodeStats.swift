import Foundation

/// Confidence statistics of one greedy transducer decode (language ID features): every joint evaluation ("step")
/// adds its softmax maximum, blank probability and entropy; every emission adds the log-probability of the token.
/// A recognizer fed a language it does not know (GigaAM on English, Parakeet EN on Russian) is less sure of its
/// tokens and spreads probability over more of them.
public struct DecodeStats: Sendable, Codable, Equatable {
    public var steps = 0
    public var emitted = 0
    /// Encoder frames decoded.
    public var frames = 0
    public var sumEmitLogProb = 0.0
    public var sumMaxProb = 0.0
    public var sumBlankProb = 0.0
    public var sumEntropy = 0.0
    /// Emissions whose token probability was below 0.5.
    public var unsureEmissions = 0

    public init() {}

    public var meanEmitLogProb: Double { emitted > 0 ? sumEmitLogProb / Double(emitted) : 0 }
    public var meanMaxProb: Double { steps > 0 ? sumMaxProb / Double(steps) : 1 }
    public var meanBlankProb: Double { steps > 0 ? sumBlankProb / Double(steps) : 1 }
    public var meanEntropy: Double { steps > 0 ? sumEntropy / Double(steps) : 0 }
    public var unsureFraction: Double { emitted > 0 ? Double(unsureEmissions) / Double(emitted) : 0 }

    /// Adds one joint evaluation: raw logits over the vocabulary (blank included) and the token picked.
    mutating func add(logits p: UnsafePointer<Float>, count: Int, blank: Int, chosen: Int) {
        var top = -Float.infinity
        for i in 0..<count where p[i] > top { top = p[i] }
        var sum = 0.0, weighted = 0.0
        for i in 0..<count {
            let z = Double(p[i] - top)
            let e = exp(z)
            sum += e
            weighted += e * z
        }
        let logSum = log(sum)
        steps += 1
        sumMaxProb += 1 / sum
        sumBlankProb += exp(Double(p[blank] - top) - logSum)
        sumEntropy += logSum - weighted / sum
        if chosen != blank {
            let lp = Double(p[chosen] - top) - logSum
            emitted += 1
            sumEmitLogProb += lp
            if lp < log(0.5) { unsureEmissions += 1 }
        }
    }

    mutating func add(logits: [Float], blank: Int, chosen: Int) {
        logits.withUnsafeBufferPointer { add(logits: $0.baseAddress!, count: $0.count, blank: blank, chosen: chosen) }
    }
}
