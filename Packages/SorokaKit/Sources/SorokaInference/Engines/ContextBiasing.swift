import Foundation

/// SentencePiece encoder over a model's piece list: Viterbi segmentation with the unigram piece scores when they are
/// known (`vocab_scores.json`, = `sentencepiece.encode`), otherwise greedy longest match. Text is normalized the
/// SentencePiece way: words are prefixed with "▁" (spaces become "▁", one leading "▁").
public struct SentencePieceEncoder: Sendable {
    public let pieces: [String]
    let ids: [String: Int]
    let scores: [Float]?
    let maxPieceLength: Int

    public init(pieces: [String], scores: [Float]? = nil) {
        self.pieces = pieces
        var ids: [String: Int] = [:]
        // Special pieces (<unk>, <0x..>) never match text.
        for (i, p) in pieces.enumerated() where !(p.hasPrefix("<") && p.hasSuffix(">")) && ids[p] == nil { ids[p] = i }
        self.ids = ids
        self.scores = scores?.count == pieces.count ? scores : nil
        maxPieceLength = pieces.map(\.count).max() ?? 1
    }

    /// Loads `vocab_scores.json` (`pieces` + `scores`) written by `export_rnnt_weights.py`.
    public init(scoresURL: URL) throws {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: scoresURL)) as? [String: Any]
        let pieces = json?["pieces"] as? [String] ?? []
        let scores = (json?["scores"] as? [NSNumber])?.map(\.floatValue)
        self.init(pieces: pieces, scores: scores)
    }

    /// Token ids of `text`, or nil when some character is not covered by any piece.
    public func encode(_ text: String) -> [Int]? {
        let words = text.split(whereSeparator: \.isWhitespace)
        guard !words.isEmpty else { return nil }
        let chars = Array("▁" + words.joined(separator: "▁"))
        return scores == nil ? longestMatch(chars) : viterbi(chars)
    }

    func longestMatch(_ chars: [Character]) -> [Int]? {
        var result: [Int] = []
        var i = 0
        while i < chars.count {
            var matched = false
            for length in stride(from: min(maxPieceLength, chars.count - i), through: 1, by: -1) {
                if let id = ids[String(chars[i..<i + length])] {
                    result.append(id)
                    i += length
                    matched = true
                    break
                }
            }
            if !matched { return nil }
        }
        return result
    }

    func viterbi(_ chars: [Character]) -> [Int]? {
        guard let scores else { return nil }
        let n = chars.count
        var best = [Float](repeating: -.infinity, count: n + 1)
        var back = [(start: Int, id: Int)](repeating: (0, -1), count: n + 1)
        best[0] = 0
        for end in 1...n {
            for start in max(0, end - maxPieceLength)..<end where best[start] > -.infinity {
                guard let id = ids[String(chars[start..<end])] else { continue }
                let score = best[start] + scores[id]
                if score > best[end] {
                    best[end] = score
                    back[end] = (start, id)
                }
            }
        }
        guard best[n] > -.infinity else { return nil }
        var result: [Int] = []
        var end = n
        while end > 0 {
            result.append(back[end].id)
            end = back[end].start
        }
        return result.reversed()
    }
}

/// Phrase boosting tree for greedy transducer decoding (contextual biasing / keyword boosting; cf. GPU-PB/TurboBias,
/// arXiv 2508.07014): an Aho–Corasick automaton over the phrases' token ids.
///
/// Every token that extends the current partial match gets `weight`; a token that breaks a partial match gets a
/// negative bonus that takes back the partial-match bonus (the part already banked is kept), so a phrase only wins
/// overall when it is completed. Russian inflects names and terms ("Шпаковский" → "Шпаковскому"), so a match is
/// banked as soon as it covers the phrase up to `inflectionSlack` trailing characters, and the tokens after that
/// point are not boosted: the model chooses the ending. The decoder adds the bonus to the non-blank token scores.
public struct PhraseBoostingTree: Sendable {
    struct Node: Sendable {
        var children: [Int: Int] = [:]
        var fail = 0
        /// Characters matched on the root → node path.
        var chars = 0
        /// Sum of the bonuses along the root → node path.
        var potential: Float = 0
        /// Part of `potential` kept when the match breaks (completed phrase or stem).
        var banked: Float = 0
        var isEnd = false
        /// The path covers a phrase except for at most `inflectionSlack` trailing characters.
        var isStem = false
    }

    public let weight: Float
    public let phraseCount: Int
    private(set) var nodes: [Node] = [Node()]

    /// - Parameters:
    ///   - phrases: token-id sequences (empty ones are ignored).
    ///   - weight: bonus per matched token, in logit (= log-probability) units.
    ///   - tokenLength: characters of a token (for `inflectionSlack`), e.g. piece length without "▁".
    ///   - inflectionSlack: trailing characters of a phrase that may differ (0: only exact phrases are banked).
    public init(phrases: [[Int]], weight: Float, tokenLength: (Int) -> Int = { _ in 1 }, inflectionSlack: Int = 0) {
        self.weight = weight
        var count = 0
        var empty = Set<Int>()  // tokens without characters (a bare "▁" word start): never boosted on their own
        for phrase in phrases where !phrase.isEmpty {
            for token in phrase where tokenLength(token) == 0 { empty.insert(token) }
            let total = phrase.reduce(0) { $0 + tokenLength($1) }
            var node = 0
            for (index, token) in phrase.enumerated() {
                if let next = nodes[node].children[token] {
                    node = next
                } else {
                    nodes.append(Node(chars: nodes[node].chars + tokenLength(token)))
                    nodes[node].children[token] = nodes.count - 1
                    node = nodes.count - 1
                }
                // A stem: all but the last `inflectionSlack` characters, at least 4 of them, beyond the first token.
                if inflectionSlack > 0, index > 0, nodes[node].chars >= max(total - inflectionSlack, 4) {
                    nodes[node].isStem = true
                }
            }
            if !nodes[node].isEnd { count += 1 }
            nodes[node].isEnd = true
        }
        phraseCount = count
        // Breadth-first from the root: potentials, banked scores and failure links.
        var queue = [0]
        var head = 0
        while head < queue.count {
            let node = queue[head]
            head += 1
            let parent = nodes[node]
            for (token, child) in parent.children {
                var f = parent.fail
                while f != 0 && nodes[f].children[token] == nil { f = nodes[f].fail }
                let target = nodes[f].children[token] ?? 0
                nodes[child].fail = target == child ? 0 : target
                // Past a stem the model picks the ending: no further boost.
                nodes[child].potential = parent.potential + (parent.isStem || empty.contains(token) ? 0 : weight)
                nodes[child].banked = nodes[child].isEnd || nodes[child].isStem ? nodes[child].potential : parent.banked
                queue.append(child)
            }
        }
    }

    public var isEmpty: Bool { nodes.count == 1 }

    func potential(_ node: Int) -> Float { nodes[node].potential }

    /// Automaton transition (goto, else follow failure links).
    public func next(_ state: Int, _ token: Int) -> Int {
        var s = state
        while true {
            if let n = nodes[s].children[token] { return n }
            if s == 0 { return 0 }
            s = nodes[s].fail
        }
    }

    /// Bonus for emitting `token` in `state`.
    public func bonus(_ state: Int, _ token: Int) -> Float {
        let n = next(state, token)
        if nodes[state].children[token] == n && n != 0 { return potential(n) - potential(state) }
        return potential(n) - potential(state) + nodes[state].banked
    }

    /// Tokens whose transition is not a plain fall-back to the root: the children along the failure chain.
    /// Every other token gets `fallbackBonus(state)`.
    func specialTokens(_ state: Int) -> [Int] {
        var tokens = Set<Int>()
        var s = state
        while true {
            tokens.formUnion(nodes[s].children.keys)
            if s == 0 { return tokens.sorted() }
            s = nodes[s].fail
        }
    }

    func fallbackBonus(_ state: Int) -> Float { -potential(state) + nodes[state].banked }

    /// Greedy decision with biasing. `rawBest` is the model's argmax (blank included). A non-blank decision becomes
    /// the biased argmax over non-blank tokens; a blank stays blank unless `overBlank` and a phrase is partially
    /// matched, in which case the best biased token wins if it beats the blank score. Blank is the last id.
    public func choose(_ logits: UnsafePointer<Float>, blank: Int, rawBest: Int, state: Int, overBlank: Bool) -> Int {
        let best = biasedArgmax(logits, count: blank, state: state)
        if rawBest != blank { return best }
        guard overBlank, state != 0 else { return blank }
        return logits[best] + bonus(state, best) > logits[blank] ? best : blank
    }

    /// Argmax over the first `count` (non-blank) tokens of `logits[k] + bonus(state, k)`; ties keep the lower id.
    public func biasedArgmax(_ logits: UnsafePointer<Float>, count: Int, state: Int) -> Int {
        let special = specialTokens(state)
        let specialSet = Set(special)
        // Best token with the fall-back bonus (membership is only checked when a token improves the running best).
        var best = -1
        var bestValue = -Float.infinity
        for k in 0..<count where logits[k] > bestValue && !specialSet.contains(k) {
            best = k
            bestValue = logits[k]
        }
        var bestScore = best < 0 ? -Float.infinity : bestValue + fallbackBonus(state)
        for k in special where k < count {
            let score = logits[k] + bonus(state, k)
            if score > bestScore || (score == bestScore && k < best) {
                best = k
                bestScore = score
            }
        }
        return max(best, 0)
    }
}
