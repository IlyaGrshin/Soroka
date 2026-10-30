import Foundation
import SorokaCore

/// What the field driver must do next (`LiveInsertionCursor`).
public enum LiveInsertionStep: Sendable, Equatable {
    /// Insert at the caret.
    case insert(String)
    /// The segment's final text does not continue what was inserted while speaking (a stable word changed later).
    /// The field holds `inserted` right before the caret: select it and replace it with `final`, verifying by
    /// read-back. If the field can't do that, insert `fallback` instead (the final text's words after the ones
    /// already inserted) and count the dictation as diverged.
    case correct(inserted: String, final: String, fallback: String)
}

/// How often stable words are inserted while the key is held (per app: `LiveInsertionPacing`).
public struct LiveInsertionPolicy: Sendable, Equatable {
    /// Insert while speaking at all (off: segment-wise insertion, as before).
    public var enabled = true
    /// A chunk goes in once it has this many words, or once `minInterval` passed since the previous chunk.
    public var minWords = 1
    public var minInterval: Double = 0
    /// Stable words kept back from the end of the stable prefix (their ending may still change).
    public var holdBack = 1
    /// A word's trailing punctuation goes in only once this many stable words follow it (the recognizer revises
    /// commas with more right context more often than words).
    public var punctuationHold = 2
    /// Confident words (training-free "emit when ready"): right after the agreed words, a run of words whose
    /// confidence (lowest token posterior of the greedy decode) is ≥ this and that are followed by at least
    /// `confidentRightContext` seconds of decoded audio goes in without waiting for the next hypothesis, `holdBack`
    /// or `punctuationHold` (its punctuation is part of the confidence). nil: agreement only.
    public var confidentWords: Float?
    public var confidentRightContext: Double = 0.24
    /// Confident words must also agree with the previous hypothesis (they then skip only `holdBack`/`punctuationHold`).
    public var confidentNeedsAgreement = false

    public init(enabled: Bool = true, minWords: Int = 1, minInterval: Double = 0, holdBack: Int = 1, punctuationHold: Int = 2,
                confidentWords: Float? = nil, confidentRightContext: Double = 0.24, confidentNeedsAgreement: Bool = false) {
        self.enabled = enabled
        self.minWords = minWords
        self.minInterval = minInterval
        self.holdBack = holdBack
        self.punctuationHold = punctuationHold
        self.confidentWords = confidentWords
        self.confidentRightContext = confidentRightContext
        self.confidentNeedsAgreement = confidentNeedsAgreement
    }

    /// Accessibility insertion (~5–30 ms, clipboard untouched): every new stable word.
    public static let fine = Self()
    /// Pasteboard + ⌘V (~60 ms + clipboard restore, one paste per chunk): ≥ 3 words or ≥ 1 s.
    public static let coarse = Self(minWords: 3, minInterval: 1.0)
    public static let off = Self(enabled: false)
}

/// Per-word evidence of a streaming hypothesis for `LiveInsertionPolicy.confidentWords`: the recognizer's confidence
/// (lowest token posterior) and the seconds of decoded audio after the word's end. Empty: agreement only.
public struct WordEvidence: Sendable, Equatable {
    public var confidence: [Float]
    public var rightContext: [Double]

    public init(confidence: [Float] = [], rightContext: [Double] = []) {
        self.confidence = confidence
        self.rightContext = rightContext
    }

    /// Words described (0 unless both arrays have the same length).
    public var count: Int { confidence.count == rightContext.count ? confidence.count : 0 }
}

/// Per-dictation cursor for inserting the stable prefix of the open segment while the user is still speaking, so
/// that the field ends up with exactly the text segment-wise insertion would produce.
///
/// Segment-wise insertion puts `format(replace(segment.text), preceding)` into the field per segment, where
/// `segment.text = fillers(raw)`. Here, for the open segment, the stable words (`DictationPartial.words[..<agreed]`
/// that also match the previous hypothesis exactly) minus `holdBack` trailing words, minus a trailing run that could
/// begin a multi-word replacement / snippet phrase / discourse filler, go through the same chain (fillers →
/// replacements → formatter with the same preceding text → voice commands → snippets). Only the part that also agrees with the whole hypothesis, cut at a word end
/// (never trailing punctuation), is inserted — so fillers are filtered before they reach the field, never inserted
/// and deleted. At the segment's commit the remainder of its final text is inserted; if the final text doesn't
/// start with what was inserted, a correction step is returned.
///
/// Pure (no I/O): the driver reads the field (`preceding`) and performs the steps.
public struct LiveInsertionCursor: Sendable {
    public var policy: LiveInsertionPolicy
    /// Raw recognizer text → segment text (the pipeline's filler removal).
    let fillers: @Sendable (String) -> String
    /// Segment text → text before formatting (the user's replacement map).
    let replacements: @Sendable (String) -> String
    /// Normalized word sequences a trailing run of stable words must not be a prefix of (held back until more
    /// follows); `whole`: also while the run is the complete phrase (its removal depends on what follows).
    let holdPhrases: [(words: [String], whole: Bool)]
    /// Punctuation and capital letters (`TextStyle`), applied by the formatter to chunks and final text alike.
    let style: TextStyle
    /// Voice commands («новая строка», «открой кавычки»), carried out in the formatted text.
    let commands: VoiceCommands
    /// Snippets, expanded in the formatted text (their own text is never styled).
    let snippets: SnippetExpander

    /// Index of the segment being inserted (earlier ones are final and fully in the field).
    public private(set) var segment = 0
    /// Formatted text of `segment` already in the field.
    public private(set) var inserted = ""
    /// Preceding text read when `segment`'s first chunk was formatted (its final text is formatted with it too).
    private var context: String??
    private var previousWords: [String] = []
    private var lastChunkAt: Double?
    /// Latest partial of a later segment (arrived before the current one's final text).
    private var pending: (segment: Int, words: [String], agreed: Int, evidence: WordEvidence, previous: [String])?
    /// Discourse fillers are removed by the commas around them («ну,», «, типа,»), so their marks are waited for
    /// even when the field gets no punctuation.
    private let fillersNeedPunctuation: Bool

    /// Totals for the dictation (metrics; no text).
    public private(set) var chunks = 0
    public private(set) var divergences = 0

    /// `replacementKeys`: keys of the replacement map (multi-word ones are held back while incomplete);
    /// `fillerPhrases`: discourse fillers when they are removed (held back while they are the last words: whether
    /// they go depends on the punctuation after them); `style`: the user's punctuation and capitalization;
    /// `commands`, `snippets`: voice commands and the user's snippets (the start of a phrase, in any case form, is
    /// held back).
    public init(policy: LiveInsertionPolicy, fillers: @escaping @Sendable (String) -> String,
                replacements: @escaping @Sendable (String) -> String = { $0 },
                replacementKeys: [String] = [], fillerPhrases: [String] = [], style: TextStyle = .standard,
                commands: VoiceCommands = .none, snippets: SnippetExpander = .none) {
        self.policy = policy
        self.style = style
        self.commands = commands
        self.snippets = snippets
        self.fillers = fillers
        self.replacements = replacements
        let keys = replacementKeys.map(Self.normalizedWords).filter { $0.count > 1 }.map { (words: $0, whole: false) }
        let phrases = fillerPhrases.map(Self.normalizedWords).filter { !$0.isEmpty }.map { (words: $0, whole: true) }
        holdPhrases = keys + phrases
        fillersNeedPunctuation = !phrases.isEmpty
    }

    /// Number of words of `inserted` (for the overlay and word timing).
    public var insertedWords: Int { Self.wordCount(inserted) }

    /// A streaming partial: `words` is the newest hypothesis of segment `segment`, its first `agreed` words agree
    /// with the previous one (LocalAgreement-2); `evidence` (optional) has per-word confidence and right context for
    /// `LiveInsertionPolicy.confidentWords`. Returns the chunk to insert now, if any. `preceding` (text left of the
    /// caret) is read once per segment, when its first chunk is formatted.
    public mutating func partial(segment: Int, words: [String], agreed: Int, evidence: WordEvidence = WordEvidence(),
                                 now: Double, preceding: () -> String?) -> String? {
        guard policy.enabled else { return nil }
        if segment > self.segment {
            pending = (segment, words, agreed, evidence, pending?.segment == segment ? pending!.words : [])
            return nil
        }
        guard segment == self.segment else { return nil }
        let previous = previousWords
        previousWords = words
        var exact = 0
        while exact < min(agreed, words.count, previous.count), words[exact] == previous[exact] { exact += 1 }
        let agreedReady = max(0, exact - max(0, policy.holdBack))
        // Confident words right after the agreed ones (their punctuation needs no further confirmation).
        func isConfident(_ i: Int) -> Bool {
            guard let threshold = policy.confidentWords, evidence.count == words.count else { return false }
            return (i < exact || !policy.confidentNeedsAgreement) && evidence.confidence[i] >= threshold
                && evidence.rightContext[i] >= policy.confidentRightContext
        }
        var n = agreedReady
        while n < words.count, isConfident(n) { n += 1 }
        while n > 0, startsHoldPhrase(Array(words[..<n])) { n -= 1 }
        // Unconfirmed punctuation: stop at that word (its mark is cut with the trailing punctuation below). Without
        // punctuation (`TextStyle`) marks never reach the field and sentence starts are lowercase: nothing to wait for,
        // unless discourse fillers are removed (that depends on the commas).
        let punctuationHold = style.punctuation || fillersNeedPunctuation ? policy.punctuationHold : 0
        if punctuationHold > 0 {
            for j in 0..<max(0, n - 1) where Self.hasTrailingMark(words[j]) && exact - 1 - j < punctuationHold
                && !isConfident(j) {
                n = j + 1
                break
            }
        }
        guard n > 0 else { return nil }
        if context == nil { context = .some(preceding()) }
        let before = context ?? nil
        let candidate = transform(words[..<n].joined(separator: " "), before)
        let whole = transform(words.joined(separator: " "), before)
        let safe = Self.agreedPrefix(candidate, whole)
        guard safe.count > inserted.count, safe.hasPrefix(inserted) else { return nil }
        let delta = String(safe.dropFirst(inserted.count))
        // The interval counts from the previous chunk, or from the segment's first insertable words.
        if lastChunkAt == nil { lastChunkAt = now }
        let due = now - (lastChunkAt ?? now) >= policy.minInterval
        guard Self.wordCount(delta) >= policy.minWords || due else { return nil }
        inserted = safe
        lastChunkAt = now
        chunks += 1
        return delta
    }

    /// The final text of segment `index` (`DictationSegment.text`). Segments in between that never came (empty after
    /// filler removal) are final with no text. Perform the returned steps in order, then call `resume`.
    public mutating func final(segment index: Int, text: String, preceding: () -> String?) -> [LiveInsertionStep] {
        guard index >= segment else { return [] }
        var steps: [LiveInsertionStep] = []
        var removed = ""
        if index > segment {
            if !inserted.isEmpty {
                removed = inserted
                steps.append(diverge(final: ""))
            }
            advance(to: index)
        }
        // No chunk of this segment went in: read the context now, exactly as segment-wise insertion does (without
        // the text the correction above removes before this one goes in).
        let before: String?
        if inserted.isEmpty {
            let read = preceding()
            before = read.map { !removed.isEmpty && $0.hasSuffix(removed) ? String($0.dropLast(removed.count)) : $0 }
        } else {
            before = context ?? nil
        }
        let full = finish(InsertionFormatter.format(replacements(text), precedingText: before, style: style), before)
        if full.hasPrefix(inserted) {
            let rest = String(full.dropFirst(inserted.count))
            if !rest.isEmpty { steps.append(.insert(rest)) }
        } else {
            steps.append(diverge(final: full))
        }
        advance(to: index + 1)
        return steps
    }

    /// After the previous segment's steps landed: a chunk from a partial of the now-current segment that arrived early.
    public mutating func resume(now: Double, preceding: () -> String?) -> String? {
        guard let pending, pending.segment == segment else { return nil }
        self.pending = nil
        previousWords = pending.previous
        return partial(segment: pending.segment, words: pending.words, agreed: pending.agreed, evidence: pending.evidence,
                       now: now, preceding: preceding)
    }

    /// The dictation ended (stream finished): a segment with chunks whose final text never came had none.
    public mutating func finish() -> [LiveInsertionStep] {
        defer { advance(to: segment + 1) }
        return inserted.isEmpty ? [] : [diverge(final: "")]
    }

    private mutating func diverge(final: String) -> LiveInsertionStep {
        divergences += 1
        return .correct(inserted: inserted, final: final, fallback: Self.remainder(of: final, after: inserted))
    }

    private mutating func advance(to index: Int) {
        segment = index
        inserted = ""
        context = nil
        previousWords = []
        lastChunkAt = nil
        if let p = pending, p.segment < index { pending = nil }
    }

    private func transform(_ raw: String, _ preceding: String?) -> String {
        finish(InsertionFormatter.format(replacements(fillers(raw)), precedingText: preceding, style: style), preceding)
    }

    /// Formatted text → voice commands → snippets.
    private func finish(_ formatted: String, _ preceding: String?) -> String {
        snippets.apply(commands.apply(formatted, preceding: preceding, capitalize: style.capitalization))
    }

    /// The last words of `words` are a proper prefix of a held phrase, or end inside one.
    private func startsHoldPhrase(_ words: [String]) -> Bool {
        if snippets.startsPhrase(words) || commands.startsPhrase(words) { return true }
        guard !holdPhrases.isEmpty else { return false }
        let tail = words.suffix(8).map { WordKey.make($0, foldYo: true) }
        for phrase in holdPhrases {
            for k in 1...min(phrase.words.count, tail.count)
            where (k < phrase.words.count || phrase.whole) && Array(tail.suffix(k)) == Array(phrase.words.prefix(k)) {
                return true
            }
        }
        return false
    }

    // MARK: - Text helpers

    /// Longest common prefix of `a` and `b` that ends right after a letter/digit where both continue with a non-word
    /// character (or end): whole words only, no trailing punctuation or space.
    static func agreedPrefix(_ a: String, _ b: String) -> String {
        let x = Array(a), y = Array(b)
        var common = 0
        while common < x.count, common < y.count, x[common] == y[common] { common += 1 }
        func isWord(_ c: Character) -> Bool { c.isLetter || c.isNumber }
        var p = common
        while p > 0 {
            let endsWord = isWord(x[p - 1])
            let boundaryX = p == x.count || !isWord(x[p])
            let boundaryY = p == y.count || !isWord(y[p])
            if endsWord, boundaryX, boundaryY { break }
            p -= 1
        }
        return String(x[..<p])
    }

    /// `final` without its first `wordCount(inserted)` words (keeps the separator before the next word).
    static func remainder(of final: String, after inserted: String) -> String {
        var skip = wordCount(inserted)
        guard skip > 0 else { return final }
        var index = final.startIndex
        var inWord = false
        while index < final.endIndex {
            let space = final[index].isWhitespace
            if !space, !inWord { inWord = true }
            if space, inWord {
                inWord = false
                skip -= 1
                if skip == 0 { return String(final[index...]) }
            }
            index = final.index(after: index)
        }
        return ""
    }

    static func hasTrailingMark(_ word: String) -> Bool {
        guard let last = word.last else { return false }
        return !(last.isLetter || last.isNumber)
    }

    static func wordCount(_ text: String) -> Int { text.split(whereSeparator: \.isWhitespace).count }

    static func normalizedWords(_ phrase: String) -> [String] {
        phrase.split(whereSeparator: \.isWhitespace).map { WordKey.make($0, foldYo: true) }.filter { !$0.isEmpty }
    }
}

/// Per-app choice of `LiveInsertionPolicy`, adapted from measured insertion cost: Accessibility apps that answer
/// quickly get every stable word; pasteboard apps (each ⌘V ~60 ms plus a clipboard restore) and slow AX apps get
/// chunks of ≥ 3 words or ≥ 1 s.
public struct LiveInsertionPacing: Sendable {
    /// Smoothed insertion time per app (ms).
    public private(set) var costMs: [String: Double] = [:]
    /// AX insertions slower than this (smoothed) are paced like the pasteboard.
    public var slowMs = 40.0

    public init() {}

    public mutating func record(app: String?, ms: Double) {
        guard let app, ms.isFinite else { return }
        costMs[app] = costMs[app].map { 0.7 * $0 + 0.3 * ms } ?? ms
    }

    public func policy(app: String?, pasteboard: Bool) -> LiveInsertionPolicy {
        if pasteboard { return .coarse }
        if let app, let cost = costMs[app], cost > slowMs { return .coarse }
        return .fine
    }
}
