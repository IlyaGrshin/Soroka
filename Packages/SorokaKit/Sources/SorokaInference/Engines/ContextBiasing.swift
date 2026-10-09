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
        /// Bonus for the token leading here: the highest weight of the phrases through this node.
        var weight: Float = 0
        var isEnd = false
        /// The path covers a phrase except for at most `inflectionSlack` trailing characters.
        var isStem = false
    }

    /// The highest phrase weight.
    public let weight: Float
    public let phraseCount: Int
    private(set) var nodes: [Node] = [Node()]

    /// - Parameters:
    ///   - phrases: token-id sequences (empty ones are ignored).
    ///   - weight: bonus per matched token, in logit (= log-probability) units.
    ///   - tokenLength: characters of a token (for `inflectionSlack`), e.g. piece length without "▁".
    ///   - inflectionSlack: trailing characters of a phrase that may differ (0: only exact phrases are banked).
    public init(phrases: [[Int]], weight: Float, tokenLength: (Int) -> Int = { _ in 1 }, inflectionSlack: Int = 0) {
        self.init(phrases: phrases.map { ($0, weight) }, tokenLength: tokenLength, inflectionSlack: inflectionSlack)
    }

    /// Phrases with their own weights (e.g. the user's terms stronger than a built-in list); a token shared by
    /// several phrases gets the highest weight among them.
    public init(phrases weighted: [(tokens: [Int], weight: Float)], tokenLength: (Int) -> Int = { _ in 1 },
                inflectionSlack: Int = 0) {
        weight = weighted.map(\.weight).max() ?? 0
        var count = 0
        var empty = Set<Int>()  // tokens without characters (a bare "▁" word start): never boosted on their own
        for (phrase, phraseWeight) in weighted where !phrase.isEmpty {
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
                nodes[node].weight = max(nodes[node].weight, phraseWeight)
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
                nodes[child].potential = parent.potential + (parent.isStem || empty.contains(token) ? 0 : nodes[child].weight)
                nodes[child].banked = nodes[child].isEnd || nodes[child].isStem ? nodes[child].potential : parent.banked
                queue.append(child)
            }
        }
        // Decoding helpers: a token that is no child along the state's failure chain (below the root) scores
        // `logits[k] + rootPotential[k] + fallbackBonus(state)`; only the few chain children need `bonus`.
        var rootPotential = [Float](repeating: 0, count: (nodes[0].children.keys.max() ?? -1) + 1)
        for (token, child) in nodes[0].children { rootPotential[token] = nodes[child].potential }
        self.rootPotential = rootPotential
        chainTokens = nodes.indices.map { node in
            var tokens = Set<Int>()
            var s = node
            while s != 0 {
                tokens.formUnion(nodes[s].children.keys)
                s = nodes[s].fail
            }
            return tokens.sorted()
        }
    }

    /// `potential` of the root's child per token id (0 for other tokens).
    private var rootPotential: [Float] = []
    /// Per node: children of the nodes on its failure chain below the root, sorted.
    private var chainTokens: [[Int]] = [[]]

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
        // Tokens off the failure chain: logit + the root child's potential (if any), plus the fall-back bonus.
        // Chain membership is only checked when a token improves the running best (the chain has a few tokens).
        let chain = chainTokens[state]
        var best = -1
        var bestValue = -Float.infinity
        let rooted = min(count, rootPotential.count)
        rootPotential.withUnsafeBufferPointer { root in
            for k in 0..<rooted {
                let value = logits[k] + root[k]
                if value > bestValue && (chain.isEmpty || !chain.contains(k)) {
                    best = k
                    bestValue = value
                }
            }
        }
        for k in rooted..<count where logits[k] > bestValue && (chain.isEmpty || !chain.contains(k)) {
            best = k
            bestValue = logits[k]
        }
        var bestScore = best < 0 ? -Float.infinity : bestValue + fallbackBonus(state)
        for k in chain where k < count {
            let score = logits[k] + bonus(state, k)
            if score > bestScore || (score == bestScore && k < best) {
                best = k
                bestScore = score
            }
        }
        return max(best, 0)
    }
}
