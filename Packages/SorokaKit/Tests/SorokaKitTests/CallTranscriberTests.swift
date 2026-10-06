import Foundation
import Testing
import SorokaAudio
import SorokaCalls
import SorokaCore

@Suite struct CallTranscriberTests {
    /// Long silences make the transcriber drop consumed audio; segments keep their call-relative times and audio.
    @Test func segmentsSurviveDroppedAudio() async throws {
        func silence(_ seconds: Double) -> [Float] { [Float](repeating: 0.001, count: Int(seconds * 16_000)) }
        func tone(_ seconds: Double) -> [Float] { (0..<Int(seconds * 16_000)).map { Float(sin(Double($0) * 0.3)) * 0.3 } }
        let audio = silence(40) + tone(2) + silence(60) + tone(3) + silence(5)
        let transcriber = CallTranscriber(speaker: .others, engine: FakeEngine(), vad: EnergyVAD(), language: .ru)
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        var position = 0
        while position < audio.count {
            let end = min(position + 1_600, audio.count)
            continuation.yield(AudioChunk(samples: Array(audio[position..<end]), startSample: position))
            position = end
        }
        continuation.finish()
        let segments = try await transcriber.run(stream)
        #expect(segments.map(\.text) == ["Фраза 2.", "Фраза 3."])
        try #require(segments.count == 2)
        #expect(abs(segments[0].start - 39.8) < 0.1)
        #expect(abs(segments[0].end - 42.25) < 0.1)
        #expect(abs(segments[1].start - 101.8) < 0.1)
        #expect(abs(segments[1].end - 105.25) < 0.1)
    }
}
