import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaText

/// Post-call pass for the app channel: diarize first, then recognize each speaker turn separately, so a
/// segment never spans a change of speaker (live VAD segmentation can, when people talk without pauses).
public enum CallFinalPass {
    /// Diarizer input: the app channel lifted by `VADInputNormalizer` (same AGC as the live VAD), so quiet remote
    /// speakers get speaker turns; recognition still runs on the original audio.
    public static func diarizationInput(_ audio: [Float]) -> [Float] {
        VADInputNormalizer.normalized(audio)
    }

    /// Merges same-speaker turns separated by short gaps, then transcribes each merged turn.
    public static func transcribeByTurns(_ audio: [Float], turns: [SpeakerTurn], engine: any ASREngine,
                                         language: Language?, mergeGap: Double = 0.5) async throws -> [TranscriptSegment] {
        var merged: [SpeakerTurn] = []
        for t in turns.sorted(by: { $0.start < $1.start }) {
            if var last = merged.last, last.speaker == t.speaker, t.start - last.end <= mergeGap {
                last.end = max(last.end, t.end)
                merged[merged.count - 1] = last
            } else {
                merged.append(t)
            }
        }
        var order: [Int: Int] = [:]
        var out: [TranscriptSegment] = []
        for t in merged {
            let from = max(0, Int(t.start * 16_000)), to = min(audio.count, Int(t.end * 16_000))
            guard to - from >= 4_800 else { continue } // < 0.3 s: not worth a pass
            let text = try await engine.transcribe(Array(audio[from..<to]), language: language).text
                .trimmingCharacters(in: .whitespaces)
            guard !text.isEmpty else { continue }
            let index = order[t.speaker] ?? { order[t.speaker] = order.count; return order.count - 1 }()
            out.append(TranscriptSegment(speaker: .remote(index), start: t.start, end: t.end,
                                         text: FillerRemover.russian.apply(text)))
        }
        return out
    }
}
