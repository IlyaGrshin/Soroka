import Foundation

/// A recognized word with times from the first sample (seconds): `start` = frame of its first token, `end` = after its last.
public struct StreamWord: Sendable, Equatable {
    public var text: String
    public var start: Double
    public var end: Double
    /// Lowest posterior of the word's tokens (punctuation included); nil when the decoder did not report it.
    public var confidence: Float?

    public init(text: String, start: Double, end: Double, confidence: Float? = nil) {
        self.text = text
        self.start = start
        self.end = end
        self.confidence = confidence
    }
}

extension GigaAMRNNTEngine {
    /// Offline pass over ≤ 30 s with word times (seconds from the first sample): pseudo-alignment for latency benches.
    /// `offsetSamples` shifts the times (aligning one segment of a longer recording).
    public func alignWords(_ samples: [Float], offsetSamples: Int = 0) async throws -> [StreamWord] {
        guard let result = try await recognize(Array(samples.prefix(30 * 16_000))) else { return [] }
        return words(result.tokens, frames: result.frames, offset: offsetSamples)
    }

    /// Groups pieces into words ("▁" starts a word); times from the emission frames (40 ms) + `offset` samples.
    /// `confidences` (per token, optional): a word's confidence is the lowest of its tokens'.
    func words(_ tokens: [Int], frames: [Int], offset: Int, confidences: [Float] = []) -> [StreamWord] {
        let frameSeconds = 0.04, base = Double(offset) / 16_000
        var words: [StreamWord] = []
        for (i, (token, frame)) in zip(tokens, frames).enumerated() where token > 0 && token < pieces.count {
            let piece = pieces[token]
            let time = base + Double(frame) * frameSeconds
            let body = piece.replacingOccurrences(of: "▁", with: "")
            let confidence = i < confidences.count ? confidences[i] : nil
            if piece.hasPrefix("▁") || words.isEmpty {
                words.append(StreamWord(text: body, start: time, end: time + frameSeconds, confidence: confidence))
            } else {
                words[words.count - 1].text += body
                words[words.count - 1].end = time + frameSeconds
                if let confidence { words[words.count - 1].confidence = min(words[words.count - 1].confidence ?? 1, confidence) }
            }
        }
        return words.filter { !$0.text.isEmpty }
    }
}
