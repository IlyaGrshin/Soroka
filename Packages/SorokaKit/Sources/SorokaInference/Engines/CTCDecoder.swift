import Foundation
import SorokaCore

/// Token vocabulary exported with the model (`vocab.json`).
public struct Vocabulary: Sendable, Codable {
    public var pieces: [String]
    public var blankID: Int
    /// SentencePiece word boundary marker, usually "▁".
    public var wordBoundary: String
    /// Token ids dropped during decoding besides blank (e.g. `<unk>`).
    public var ignoredIDs: Set<Int> = []

    enum CodingKeys: String, CodingKey {
        case pieces, blankID = "blank_id", wordBoundary = "word_boundary", spaceMarker = "space_marker", unkID = "unk_id"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        pieces = try c.decode([String].self, forKey: .pieces)
        blankID = try c.decode(Int.self, forKey: .blankID)
        wordBoundary = try c.decodeIfPresent(String.self, forKey: .wordBoundary)
            ?? c.decodeIfPresent(String.self, forKey: .spaceMarker) ?? "▁"
        if let unk = try c.decodeIfPresent(Int.self, forKey: .unkID) { ignoredIDs = [unk] }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(pieces, forKey: .pieces)
        try c.encode(blankID, forKey: .blankID)
        try c.encode(wordBoundary, forKey: .wordBoundary)
    }

    public init(pieces: [String], blankID: Int, wordBoundary: String = "▁") {
        self.pieces = pieces
        self.blankID = blankID
        self.wordBoundary = wordBoundary
    }

    public init(url: URL) throws {
        self = try JSONDecoder().decode(Vocabulary.self, from: Data(contentsOf: url))
    }
}

/// Greedy CTC decoding: argmax per frame → collapse repeats → drop blanks → join pieces.
public struct CTCGreedyDecoder: Sendable {
    public let vocabulary: Vocabulary
    /// Seconds of audio per output frame (encoder stride × hop / sample rate).
    public let frameDuration: Double

    public init(vocabulary: Vocabulary, frameDuration: Double) {
        self.vocabulary = vocabulary
        self.frameDuration = frameDuration
    }

    /// `logits` laid out [frames, vocab] row-major.
    public func decode(logits: UnsafeBufferPointer<Float>, frames: Int, vocabSize: Int) -> (text: String, words: [Word]) {
        var tokens: [(id: Int, frame: Int)] = []
        var previous = -1
        for t in 0..<frames {
            let row = logits.baseAddress! + t * vocabSize
            var best = 0
            var bestValue = row[0]
            for v in 1..<vocabSize where row[v] > bestValue {
                bestValue = row[v]
                best = v
            }
            if best != previous && best != vocabulary.blankID { tokens.append((best, t)) }
            previous = best
        }
        return assemble(tokens)
    }

    func assemble(_ tokens: [(id: Int, frame: Int)]) -> (text: String, words: [Word]) {
        var words: [Word] = []
        var current = ""
        var start = 0.0
        var end = 0.0
        let marker = vocabulary.wordBoundary
        func flush() {
            if !current.isEmpty { words.append(Word(text: current, start: start, end: end)) }
            current = ""
        }
        for token in tokens where token.id < vocabulary.pieces.count && !vocabulary.ignoredIDs.contains(token.id) {
            var piece = vocabulary.pieces[token.id]
            let time = Double(token.frame) * frameDuration
            if piece.hasPrefix(marker) {
                flush()
                piece.removeFirst(marker.count)
                start = time
            } else if current.isEmpty {
                start = time
            }
            current += piece
            end = time + frameDuration
        }
        flush()
        return (words.map(\.text).joined(separator: " "), words)
    }
}
