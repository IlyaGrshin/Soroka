import Foundation
import SorokaCore
@testable import SorokaInference
import SorokaText
import Testing

@Suite struct TinyASREngineTests {
    @Test func wordsJoinWithSpacesUnlessMarked() throws {
        let json = #"[{"text":"Привет,","start":0.52,"end":0.90},{"text":"мир","start":1,"end":1.2},{"text":"!","start":1.2,"end":1.3,"join":true}]"#
        #expect(TinyASREngine.text(try TinyASREngine.words(json: Data(json.utf8))) == "Привет, мир!")
        #expect(TinyASREngine.text([]).isEmpty)
    }

    @Test func quietAudioIsRaisedLoudIsNot() {
        let pad = TinyASREngine.padding
        let quiet = TinyASREngine.conditioned([0.01, -0.02])
        #expect(quiet.count == 2 + 2 * pad && quiet.first == 0 && abs(quiet[pad + 1] + 0.5) < 1e-5)
        #expect(TinyASREngine.conditioned([0.8, -0.9])[pad] == 0.8)
        #expect(TinyASREngine.conditioned([1e-5])[pad] <= 1.001e-3) // near-silence: the gain is capped
        #expect(TinyASREngine.conditioned([0, 0]).allSatisfy { $0 == 0 })
    }

    @Test func missingOrBrokenModelThrows() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = directory.appending(path: "x.tzf")
        await #expect(throws: SorokaError.self) { try await TinyASREngine(modelURL: model, language: .de).prepare() }
        try Data("not a model".utf8).write(to: model)
        try Data("nor this".utf8).write(to: directory.appending(path: "silero_vad.onnx"))
        await #expect(throws: SorokaError.self) { try await TinyASREngine(modelURL: model, language: .de).prepare() }
    }

    /// Words of other languages that the English or Russian filler rules would delete.
    @Test func otherLanguagesKeepTheirShortWords() {
        #expect(FillerRemover.for(.de).apply("Er sagt, er kommt um drei.") == "Er sagt, er kommt um drei.")
        #expect(FillerRemover.for(.pt).apply("Um dia, hmm, eu vou.") == "Um dia, eu vou.")
        #expect(FillerRemover.for(.uk).apply("А вот і він, 5 м.") == "А вот і він, 5 м.")
    }
}
