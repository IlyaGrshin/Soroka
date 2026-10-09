import Foundation

/// A word substitution the user made in dictated text: `from` as it was inserted, `to` as the user wrote it.
/// Only these words are ever stored (never the sentence around them).
public struct CorrectionPair: Codable, Sendable, Hashable {
    public var from: String
    public var to: String

    public init(from: String, to: String) {
        self.from = from
        self.to = to
    }

    /// Identity for counting and the block list: `from` as `ReplacementMap` matches it (any case, ё = е), `to` exact.
    public var id: String { ReplacementMap.key(from) + "\u{1F}" + to }

    /// The target has Latin letters: the Russian model can't write it, so only a replacement helps.
    public var targetIsLatin: Bool { CorrectionDiff.hasLatin(to) }

    /// What goes into the replacements: Latin targets always; Cyrillic ones when the inserted form differs beyond case.
    public var replacement: (from: String, to: String)? {
        targetIsLatin || ReplacementMap.key(from) != ReplacementMap.key(to) ? (from, to) : nil
    }

    /// What goes into the recognizer's terms (biasing): Cyrillic targets only.
    public var term: String? { targetIsLatin ? nil : to }
}

/// Word-level diff of the inserted text and the user's correction of it (`InsertionReadback.Outcome.corrected`), and
/// the filter that keeps only edits that look like recognition errors of names and terms:
///
/// - substitutions of 1–3 words by 1–3 words; pure insertions and deletions (filler words) are skipped, and so is a
///   whole region with more than `maxEdits` changed spots (a rewrite);
/// - words are compared without the punctuation around them (punctuation fixes never show up);
/// - both sides have letters (no «пять → 5»);
/// - case-only edits only when they add capitals and not at a sentence start («youtube → YouTube» mid-sentence);
/// - a Latin target («ютуб → YouTube», «сорока → Soroka», «джира → Jira») must sound alike: the normalized edit distance
///   of the phonetic keys (`phoneticKey`, Cyrillic transliterated to a coarse Latin spelling) ≤ `latinThreshold`;
/// - a Cyrillic target must be a capitalized name or term away from a sentence start (lowercase edits are grammar:
///   «пошёл → пошла») and closer: ≤ `cyrillicThreshold` («гитлап → Гитлаб», «Мкртчан → Мкртчян»). «Илюха → Илья» is
///   rejected (0.33): a different form of the name, not a misheard one, and a replacement would rewrite every «Илюха».
public enum CorrectionDiff {
    public static let maxWords = 3
    public static let maxEdits = 3
    /// Longer regions are skipped (the diff is quadratic in words).
    public static let maxTokens = 200
    public static let latinThreshold = 0.4
    public static let cyrillicThreshold = 0.3

    struct Token: Equatable {
        /// The word without punctuation around it.
        var core: String
        /// First word of the text, or the previous word ends a sentence.
        var sentenceStart: Bool
    }

    /// Candidate pairs of one corrected dictation (deduplicated, in text order).
    public static func pairs(inserted: String, corrected: String) -> [CorrectionPair] {
        let a = tokens(inserted), b = tokens(corrected)
        guard a.count <= maxTokens, b.count <= maxTokens else { return [] }
        let edits = hunks(a.map(\.core), b.map(\.core))
        guard edits.count <= maxEdits else { return [] }
        var seen = Set<String>()
        return edits.compactMap { accept(from: Array(a[$0.a]), to: Array(b[$0.b])) }.filter { seen.insert($0.id).inserted }
    }

    /// One substitution through the filters above; nil if rejected.
    static func accept(from: [Token], to: [Token]) -> CorrectionPair? {
        guard (1...maxWords).contains(from.count), (1...maxWords).contains(to.count) else { return nil }
        let source = from.map(\.core).joined(separator: " "), target = to.map(\.core).joined(separator: " ")
        guard source != target, source.contains(where: \.isLetter), target.contains(where: \.isLetter) else { return nil }
        let sentenceStart = from[0].sentenceStart || to[0].sentenceStart
        if ReplacementMap.key(source) == ReplacementMap.key(target) {
            // Case (or ё) only: worth it when capitals were added away from a sentence start.
            guard !sentenceStart, uppercaseCount(target) > uppercaseCount(source) else { return nil }
            return CorrectionPair(from: source, to: target)
        }
        let latin = hasLatin(target)
        if !latin {
            guard !sentenceStart, target.first?.isUppercase == true else { return nil }
        }
        let threshold = latin ? latinThreshold : cyrillicThreshold
        guard distance(phoneticKey(source), phoneticKey(target)) <= threshold else { return nil }
        return CorrectionPair(from: source, to: target)
    }

    // MARK: - Words

    static func tokens(_ text: String) -> [Token] {
        var out: [Token] = []
        var startNext = true
        for raw in text.split(whereSeparator: \.isWhitespace) {
            let core = raw.drop { !$0.isLetter && !$0.isNumber }.reversed().drop { !$0.isLetter && !$0.isNumber }.reversed()
            let word = String(core)
            if !word.isEmpty { out.append(Token(core: word, sentenceStart: startNext)) }
            // «Готово.» / «Да?!» / «так…»» end a sentence; a lone «—» or «,» keeps the state.
            let trailing = raw.reversed().drop { "\"'»”)]".contains($0) }
            if let last = trailing.first, ".!?…".contains(last) {
                startNext = true
            } else if !word.isEmpty {
                startNext = false
            }
        }
        return out
    }

    /// Changed spots between two word lists (longest common subsequence, exact words): ranges in `a` and in `b`.
    static func hunks(_ a: [String], _ b: [String]) -> [(a: Range<Int>, b: Range<Int>)] {
        let n = a.count, m = b.count
        // lcs[i][j]: LCS length of a[i...] and b[j...].
        var lcs = Array(repeating: Array(repeating: 0, count: m + 1), count: n + 1)
        for i in stride(from: n - 1, through: 0, by: -1) {
            for j in stride(from: m - 1, through: 0, by: -1) {
                lcs[i][j] = a[i] == b[j] ? lcs[i + 1][j + 1] + 1 : max(lcs[i + 1][j], lcs[i][j + 1])
            }
        }
        var out: [(a: Range<Int>, b: Range<Int>)] = []
        var i = 0, j = 0, startA = 0, startB = 0
        func close() {
            if startA < i || startB < j { out.append((startA..<i, startB..<j)) }
        }
        while i < n || j < m {
            if i < n, j < m, a[i] == b[j] {
                close()
                i += 1
                j += 1
                startA = i
                startB = j
            } else if j >= m || (i < n && lcs[i + 1][j] >= lcs[i][j + 1]) {
                i += 1
            } else {
                j += 1
            }
        }
        close()
        return out
    }

    // MARK: - Sounds alike

    static func hasLatin(_ text: String) -> Bool {
        text.unicodeScalars.contains { ("a"..."z").contains($0) || ("A"..."Z").contains($0) }
    }

    private static func uppercaseCount(_ text: String) -> Int { text.filter(\.isUppercase).count }

    private static let cyrillic: [Character: String] = [
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i", "й": "i",
        "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
        "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "iu", "я": "ia",
    ]

    /// English spellings → the alphabet of the transliteration above (first match at each position, longest first).
    private static let latinRules: [(String, String)] = [
        ("tion", "shn"), ("sch", "sh"), ("tch", "ch"), ("ch", "ch"), ("sh", "sh"), ("ph", "f"), ("th", "t"), ("wh", "v"),
        ("ck", "k"), ("kh", "h"), ("ou", "u"), ("oo", "u"), ("ee", "i"), ("ea", "i"), ("ce", "se"), ("ci", "si"),
        ("cy", "si"), ("c", "k"), ("x", "ks"), ("q", "k"), ("w", "v"), ("j", "dzh"), ("y", "i"),
    ]

    /// A coarse spelling of how `text` sounds, the same for «ютуб» and «YouTube» («iutub»), «джира» and «Jira»
    /// («dzhira»): Cyrillic transliterated, common English digraphs and a silent final «e» folded, spaces and
    /// punctuation dropped, doubled letters collapsed.
    public static func phoneticKey(_ text: String) -> String {
        var out = ""
        for word in text.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }) {
            if hasLatin(String(word)) {
                var w = Substring(word)
                if w.count > 3, w.last == "e", let before = w.dropLast().last, !"aeiouyc".contains(before) { w = w.dropLast() }
                var rest = w
                while let first = rest.first {
                    if let (pattern, value) = latinRules.first(where: { rest.hasPrefix($0.0) }) {
                        out += value
                        rest = rest.dropFirst(pattern.count)
                    } else {
                        out.append(first)
                        rest = rest.dropFirst()
                    }
                }
            } else {
                for ch in word { out += cyrillic[ch] ?? String(ch) }
            }
        }
        var collapsed = ""
        for ch in out where ch != collapsed.last { collapsed.append(ch) }
        return collapsed
    }

    /// Levenshtein distance divided by the longer length (0 = same, 1 = nothing in common).
    public static func distance(_ a: String, _ b: String) -> Double {
        let x = Array(a), y = Array(b)
        guard !x.isEmpty, !y.isEmpty else { return x.isEmpty && y.isEmpty ? 0 : 1 }
        var row = Array(0...y.count)
        for i in 1...x.count {
            var previous = row[0]
            row[0] = i
            for j in 1...y.count {
                let current = row[j]
                row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (x[i - 1] == y[j - 1] ? 0 : 1))
                previous = current
            }
        }
        return Double(row[y.count]) / Double(max(x.count, y.count))
    }
}

/// Pairs seen in corrections, the ones added to the vocabulary and the ones the user removed. Words only, on this Mac.
/// A pair is added after `confirmations` corrected dictations (one count per dictation); unconfirmed pairs are dropped
/// after `candidateLifetime`, and at most `maxCandidates` are kept (the least recently seen go first). A removed pair is
/// blocked and never added again.
public struct CorrectionMemory: Codable, Sendable, Equatable {
    public struct Candidate: Codable, Sendable, Equatable {
        public var pair: CorrectionPair
        public var count: Int
        public var lastSeen: Date
    }

    public struct Entry: Codable, Sendable, Equatable {
        public var pair: CorrectionPair
        public var added: Date
    }

    public static let confirmations = 2
    public static let maxCandidates = 200
    public static let candidateLifetime: TimeInterval = 30 * 86_400
    public static let maxBlocked = 500

    public private(set) var candidates: [Candidate] = []
    public private(set) var learned: [Entry] = []
    public private(set) var blocked: [CorrectionPair] = []

    public init() {}

    /// Counts the pairs of one corrected dictation. `known`: already in the user's own vocabulary (not counted).
    /// Returns the pairs added to `learned` now.
    public mutating func observe(_ pairs: [CorrectionPair], now: Date,
                                 known: (CorrectionPair) -> Bool = { _ in false }) -> [CorrectionPair] {
        expire(now: now)
        var added: [CorrectionPair] = []
        var seen = Set<String>()
        for pair in pairs where seen.insert(pair.id).inserted {
            guard !blocked.contains(where: { $0.id == pair.id }), !learned.contains(where: { $0.pair.id == pair.id }),
                  !known(pair) else { continue }
            if let index = candidates.firstIndex(where: { $0.pair.id == pair.id }) {
                candidates[index].count += 1
                candidates[index].lastSeen = now
                candidates[index].pair = pair
            } else {
                candidates.append(Candidate(pair: pair, count: 1, lastSeen: now))
            }
            if let index = candidates.firstIndex(where: { $0.pair.id == pair.id }),
               candidates[index].count >= Self.confirmations {
                candidates.remove(at: index)
                learned.append(Entry(pair: pair, added: now))
                added.append(pair)
            }
        }
        if candidates.count > Self.maxCandidates {
            candidates.sort { $0.lastSeen > $1.lastSeen }
            candidates.removeLast(candidates.count - Self.maxCandidates)
        }
        return added
    }

    /// Drops candidates not seen for `candidateLifetime`.
    public mutating func expire(now: Date) {
        candidates.removeAll { now.timeIntervalSince($0.lastSeen) > Self.candidateLifetime }
    }

    /// Removes a learned pair and blocks it (it is never added again).
    public mutating func remove(_ pair: CorrectionPair) {
        learned.removeAll { $0.pair.id == pair.id }
        candidates.removeAll { $0.pair.id == pair.id }
        if !blocked.contains(where: { $0.id == pair.id }) { blocked.append(pair) }
        if blocked.count > Self.maxBlocked { blocked.removeFirst(blocked.count - Self.maxBlocked) }
    }

    /// Replacements of the learned pairs, oldest first.
    public var replacements: [(from: String, to: String)] { learned.compactMap(\.pair.replacement) }

    /// Terms of the learned pairs, oldest first.
    public var terms: [String] { learned.compactMap(\.pair.term) }
}

extension CorrectionMemory {
    /// The memory saved under `key` (empty when there is none or it can't be decoded), stale candidates dropped.
    public static func load(from defaults: UserDefaults, key: String, now: Date = Date()) -> CorrectionMemory {
        var memory = defaults.data(forKey: key).flatMap { try? JSONDecoder().decode(CorrectionMemory.self, from: $0) }
            ?? CorrectionMemory()
        memory.expire(now: now)
        return memory
    }

    public func save(to defaults: UserDefaults, key: String) {
        if let data = try? JSONEncoder().encode(self) { defaults.set(data, forKey: key) }
    }

    /// How many corrected dictations a pending pair has been seen in (nil: not pending).
    public func count(of pair: CorrectionPair) -> Int? {
        candidates.first { $0.pair.id == pair.id }?.count
    }
}
