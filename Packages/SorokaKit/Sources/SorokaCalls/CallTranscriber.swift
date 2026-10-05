import Foundation
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
import SorokaText

/// Live transcription of one call channel: VAD cuts at pauses (or at `maxSegment`), each segment is recognized
/// concurrently and emitted in order with call-relative timestamps.
public actor CallTranscriber {
    public let speaker: Speaker
    let engine: any ASREngine
    let vad: any VoiceActivityDetector
    let language: Language?
    public var minPause: Double = 0.5
    public var maxSegment: Double = 20
    /// Lift quiet input for the VAD only (`VADInputNormalizer`); recognition gets the original samples.
    public var normalizeVADInput = true
    /// Counters for benches: VAD frames seen and frames judged speech.
    public private(set) var vadFrames = 0
    public private(set) var speechFrames = 0

    private var samples: [Float] = []
    private var committed = 0
    private var vadPosition = 0
    private var silenceRun = 0
    private var speech = false
    private var normalizer = VADInputNormalizer()
    private var tasks: [(start: Int, end: Int, task: Task<Transcription, Error>)] = []

    public init(speaker: Speaker, engine: any ASREngine, vad: any VoiceActivityDetector, language: Language?,
                normalizeVADInput: Bool = true) {
        self.normalizeVADInput = normalizeVADInput
        self.speaker = speaker
        self.engine = engine
        self.vad = vad
        self.language = language
    }

    /// Consumes the source until it finishes; returns the channel's segments.
    public func run(_ chunks: AsyncStream<AudioChunk>) async throws -> [TranscriptSegment] {
        await vad.reset()
        normalizer.reset()
        for await chunk in chunks { try await append(chunk.samples) }
        if speech || committed < samples.count { cut(at: samples.count) }
        var out: [TranscriptSegment] = []
        for t in tasks {
            let result = try await t.task.value
            let text = result.text.trimmingCharacters(in: .whitespaces)
            if !text.isEmpty {
                let fillers = result.language == .en ? FillerRemover.english : FillerRemover.russian
                out.append(TranscriptSegment(speaker: speaker, start: Double(t.start) / 16_000, end: Double(t.end) / 16_000,
                                             text: fillers.apply(text), language: result.language))
            }
        }
        return out
    }

    private func append(_ chunk: [Float]) async throws {
        samples += chunk
        let frame = vad.frameSize
        while vadPosition + frame <= samples.count {
            var window = Array(samples[vadPosition..<vadPosition + frame])
            if normalizeVADInput { window = normalizer.process(window) }
            let p = try await vad.speechProbability(window)
            vadPosition += frame
            vadFrames += 1
            if p >= 0.5 {
                speechFrames += 1
                if !speech { committed = max(committed, vadPosition - frame - 3_200) } // 200 ms pre-roll, skip silence
                speech = true
                silenceRun = 0
            } else {
                silenceRun += frame
            }
            let length = vadPosition - committed
            if speech, silenceRun >= Int(minPause * 16_000) || length >= Int(maxSegment * 16_000) {
                cut(at: vadPosition - silenceRun / 2)
            }
        }
    }

    private func cut(at end: Int) {
        guard end > committed else { return }
        let start = committed
        let segment = Array(samples[start..<end])
        committed = end
        speech = false
        silenceRun = 0
        let engine = engine
        let language = language
        tasks.append((start, end, Task(priority: .utility) { try await engine.transcribe(segment, language: language) }))
    }
}
