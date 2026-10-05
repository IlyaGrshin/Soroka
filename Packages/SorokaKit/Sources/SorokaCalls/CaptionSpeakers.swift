import os
import Foundation
import SorokaAudio
import SorokaInference

/// Attributes committed caption words to live speaker labels by time.
///
/// Labels (`LiveSpeakerLabeller`, ≈ 1–1.5 s behind) usually arrive a little after the words they cover, so timed
/// words are held until the label timeline reaches them (at most `maxHold` seconds of newer speech), then released
/// in pieces of one speaker each. A new caption line starts only when a released piece belongs to a different
/// speaker than the current line: the labeller already confirmed the turn, so short blips never split a line.
/// Untimed text (Parakeet captions) goes to the most recent labelled speaker.
public struct CaptionSpeakerAligner: Sendable {
    /// Text to append (words with leading spaces) and its speaker (nil = no label yet).
    public struct Piece: Sendable, Equatable {
        public var speaker: Int?
        public var text: String
    }

    public var maxHold: Double
    /// Speaker of the current caption line.
    public private(set) var speaker: Int?
    private var spans: [SpeakerSpan] = []
    private var decidedUntil = 0.0
    private var pending: [StreamWord] = []
    /// End of the last released word (pause detection at speaker changes).
    private var lastWordEnd = -Double.infinity

    public init(maxHold: Double = 1.5) {
        self.maxHold = maxHold
    }

    /// Committed words held until their speaker is known.
    public var pendingText: String { pending.map { " " + $0.text }.joined() }

    /// New confirmed labels; returns words they release.
    public mutating func add(_ labels: LiveSpeakerLabels) -> [Piece] {
        for span in labels.spans {
            if let last = spans.last, last.speaker == span.speaker, span.start - last.end < 0.05 {
                spans[spans.count - 1].end = span.end
            } else {
                spans.append(span)
            }
        }
        decidedUntil = max(decidedUntil, labels.decidedUntil, spans.last?.end ?? 0)
        // Keep the last minute of labels (words are never older than `maxHold` + the captions delay).
        if let last = spans.last, spans.count > 200 { spans.removeAll { $0.end < last.end - 60 } }
        return release(force: false)
    }

    /// Committed words with call-relative times (GigaAM captions).
    public mutating func add(words: [StreamWord]) -> [Piece] {
        pending += words
        return release(force: false)
    }

    /// Committed text without times: attributed to the latest labelled speaker.
    public mutating func add(text: String) -> [Piece] {
        var out = release(force: true)
        let s = spans.last?.speaker ?? speaker
        speaker = s
        out.append(Piece(speaker: s, text: text))
        return out
    }

    /// Releases everything still held (end of captions).
    public mutating func flush() -> [Piece] { release(force: true) }

    private mutating func release(force: Bool) -> [Piece] {
        let newest = pending.last?.end ?? 0
        var out: [Piece] = []
        while let word = pending.first, force || word.end <= decidedUntil + 1e-6 || newest - word.end > maxHold {
            pending.removeFirst()
            let s = speakerOf(word, pauseBefore: word.start - lastWordEnd) ?? speaker
            lastWordEnd = word.end
            speaker = s
            if let last = out.last, last.speaker == s {
                out[out.count - 1].text += " " + word.text
            } else {
                out.append(Piece(speaker: s, text: " " + word.text))
            }
        }
        return out
    }

    /// The span overlapping the word most, else the nearest one within 0.5 s of its middle.
    /// Turn onsets come out of the labeller a little late (its probabilities ramp up over the first syllables), so a
    /// word that follows a pause and is followed within `onsetSlack` by a different speaker's span belongs to that
    /// speaker — otherwise the first word of each turn sticks to the previous line.
    func speakerOf(_ word: StreamWord, pauseBefore: Double = 0, onsetSlack: Double = 0.35) -> Int? {
        if pauseBefore >= 0.15,
           let next = spans.first(where: { $0.start > word.start && $0.start - word.start <= onsetSlack }),
           let current = overlapSpeaker(word), next.speaker != current {
            return next.speaker
        }
        return overlapSpeaker(word)
    }

    private func overlapSpeaker(_ word: StreamWord) -> Int? {
        var best: (overlap: Double, speaker: Int)?
        for span in spans.reversed() {
            if span.end < word.start - 1 { break }
            let overlap = min(span.end, word.end) - max(span.start, word.start)
            if overlap > 0, overlap > (best?.overlap ?? 0) { best = (overlap, span.speaker) }
        }
        if let best { return best.speaker }
        let middle = (word.start + word.end) / 2
        let near = spans.min { distance($0, middle) < distance($1, middle) }
        return near.flatMap { distance($0, middle) <= 0.5 ? $0.speaker : nil }
    }

    private func distance(_ span: SpeakerSpan, _ t: Double) -> Double {
        t < span.start ? span.start - t : t > span.end ? t - span.end : 0
    }
}

/// Runs a live speaker labeller over a tap stream until it ends.
public enum LiveSpeakerLabelling {
    public static func run(_ labeller: any LiveSpeakerLabeller, _ chunks: AsyncStream<AudioChunk>,
                           onLabels: @Sendable (LiveSpeakerLabels) async -> Void) async {
        var reported = 0.0
        for await chunk in chunks {
            let labels: LiveSpeakerLabels
            do { labels = try await labeller.feed(chunk.samples) } catch {
                speakerLog.error("speaker labeller failed: \(String(describing: error), privacy: .public)")
                continue
            }
            if !labels.spans.isEmpty {
                speakerLog.debug("labels: \(labels.spans.count) spans, speakers \(Set(labels.spans.map(\.speaker)).sorted(), privacy: .public), decided \(labels.decidedUntil, format: .fixed(precision: 1)) s")
            }
            // Silence also moves the decided time (held words are released by it).
            if !labels.spans.isEmpty || labels.decidedUntil - reported >= 0.1 {
                reported = labels.decidedUntil
                await onLabels(labels)
            }
        }
        if let labels = try? await labeller.finish(), !labels.spans.isEmpty { await onLabels(labels) }
    }
}

private let speakerLog = Logger(subsystem: "com.soroka.app", category: "speakers")
