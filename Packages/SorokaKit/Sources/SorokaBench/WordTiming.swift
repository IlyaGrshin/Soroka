import Foundation
import SorokaInference
import SorokaMetrics
import SorokaPipelines

/// Word-level "spoken → visible" latency of dictation (perf-dictation).
///
/// The display is what the user sees while holding the key: inserted segments followed by the live partial.
/// For every word of the final text, the time it was first shown at its position with its final spelling (case and
/// punctuation ignored) is compared with the end of that word in an offline pass over the same audio
/// (GigaAM rnnt emission frames: a pseudo-alignment, ±40 ms).
enum WordTiming {
    /// Word without case and punctuation.
    static func key<S: StringProtocol>(_ word: S) -> String { word.lowercased().filter { $0.isLetter || $0.isNumber } }

    static func words(_ text: String) -> [String] {
        text.split(whereSeparator: \.isWhitespace).map(key).filter { !$0.isEmpty }
    }

    static func firstWord(_ text: String) -> String? { words(text).first }

    /// Moves the speech onset (first 20 ms frame within 20 dB of the loud frames) to `seconds` after the start:
    /// trims leading silence or pads it with low-level noise.
    static func withLeadIn(_ audio: [Float], seconds: Double) -> [Float] {
        let frame = 320
        let rms = stride(from: 0, to: max(0, audio.count - frame), by: frame).map { start -> Float in
            var sum: Float = 0
            for i in start..<start + frame { sum += audio[i] * audio[i] }
            return (sum / Float(frame)).squareRoot()
        }
        guard !rms.isEmpty else { return audio }
        let loud = rms.sorted()[Int(Double(rms.count - 1) * 0.95)]
        let onset = (rms.firstIndex { $0 >= loud * 0.1 } ?? 0) * frame
        let target = Int(seconds * 16_000)
        if onset >= target { return Array(audio[(onset - target)...]) }
        var generator = SplitMix(seed: 7)
        let pad = (0..<(target - onset)).map { _ in Float(generator.unit() - 0.5) * 2e-4 }
        return pad + audio
    }

    struct Display {
        private var segmentWords: [String] = []
        private var partialWords: [String] = []
        /// Position → (word, time it got that word, ms since the first sample).
        private var shown: [Int: (key: String, ms: Double)] = [:]
        /// Position → time its segment was delivered (inserted into the field).
        private var segmentAt: [Int: Double] = [:]
        private var partialUpdates = 0
        private var rewrites = 0

        mutating func apply(_ event: DictationEvent, at ms: Double) {
            switch event {
            case .segment(let segment):
                let words = WordTiming.words(segment.text)
                for i in segmentWords.count..<segmentWords.count + words.count { segmentAt[i] = ms }
                segmentWords += words
                partialWords = []
                refresh(at: ms, cleared: true)
            case .partial(let partial):
                if partial.isEmpty {
                    // Commit: the tail is being finalized; its words come back as a segment ~20 ms later.
                    partialWords = []
                    refresh(at: ms, cleared: true)
                } else {
                    partialUpdates += 1
                    let next = WordTiming.words(partial.text)
                    for (i, w) in partialWords.enumerated() where i < next.count && next[i] != w { rewrites += 1 }
                    partialWords = next
                    refresh(at: ms, cleared: false)
                }
            }
        }

        private mutating func refresh(at ms: Double, cleared: Bool) {
            let now = segmentWords + partialWords
            for (i, w) in now.enumerated() where shown[i]?.key != w { shown[i] = (w, ms) }
            // Words that vanished from a revised hypothesis are no longer visible (a commit's gap is not counted).
            if !cleared { for i in shown.keys where i >= now.count { shown[i] = nil } }
        }

        func record(alignment: [StreamWord], speed: Double, audioSeconds: Double) {
            let recorder = PerfRecorder.shared
            recorder.record("dictation.partial_updates_per_s", Double(partialUpdates) / max(audioSeconds, 1e-9))
            recorder.record("dictation.partial_rewrites_per_min", Double(rewrites) / max(audioSeconds / 60, 1e-9))
            guard !alignment.isEmpty else { return }
            let final = segmentWords
            let reference = alignment.map { WordTiming.key($0.text) }
            for (i, j) in WordTiming.lcs(final, reference) {
                let end = alignment[j].end * 1000 / speed
                if let seen = shown[i], seen.key == final[i] {
                    recorder.record("dictation.word_visible_ms", max(0, seen.ms - end))
                }
                if let inserted = segmentAt[i] { recorder.record("dictation.word_inserted_ms", max(0, inserted - end)) }
            }
        }
    }

    /// Index pairs of a longest common subsequence.
    static func lcs(_ a: [String], _ b: [String]) -> [(Int, Int)] {
        guard !a.isEmpty, !b.isEmpty else { return [] }
        var table = [[Int]](repeating: [Int](repeating: 0, count: b.count + 1), count: a.count + 1)
        for i in stride(from: a.count - 1, through: 0, by: -1) {
            for j in stride(from: b.count - 1, through: 0, by: -1) {
                table[i][j] = a[i] == b[j] ? table[i + 1][j + 1] + 1 : max(table[i + 1][j], table[i][j + 1])
            }
        }
        var pairs: [(Int, Int)] = []
        var i = 0, j = 0
        while i < a.count, j < b.count {
            if a[i] == b[j] {
                pairs.append((i, j))
                i += 1
                j += 1
            } else if table[i + 1][j] >= table[i][j + 1] {
                i += 1
            } else {
                j += 1
            }
        }
        return pairs
    }
}
