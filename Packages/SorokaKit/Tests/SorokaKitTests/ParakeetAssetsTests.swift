import Foundation
import Testing
@testable import SorokaInference

@Suite struct ParakeetAssetsTests {
    static func directory(_ files: [String]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "parakeet-\(UUID().uuidString)")
        for file in files {
            try FileManager.default.createDirectory(at: dir.appending(path: file), withIntermediateDirectories: true)
        }
        return dir
    }

    @Test func splitLayoutResolvesSiblings() throws {
        let dir = try Self.directory(["p_stream_pal6.mlmodelc", "p_offline_pal6.mlmodelc", "p_step_fp16.mlmodelc"])
        let assets = ParakeetEngine.Assets.resolve(dir.appending(path: "p_stream_pal6.mlmodelc"))
        #expect(assets.stream.lastPathComponent == "p_stream_pal6.mlmodelc")
        #expect(assets.offline.lastPathComponent == "p_offline_pal6.mlmodelc")
        #expect(assets.step.lastPathComponent == "p_step_fp16.mlmodelc")
        #expect(assets.all.count == 3)
    }

    @Test func missingPartsFallBackToTheGivenAsset() throws {
        let dir = try Self.directory(["p_stream_pal6.mlmodelc", "p_step_fp16.mlmodelc"])
        let url = dir.appending(path: "p_stream_pal6.mlmodelc")
        let assets = ParakeetEngine.Assets.resolve(url)
        #expect(assets.offline == url)
        #expect(assets.step.lastPathComponent == "p_step_fp16.mlmodelc")
    }

    @Test func legacySingleAssetServesEverything() {
        let url = URL(filePath: "/tmp/parakeet_unified_en_pal6.mlmodelc")
        let assets = ParakeetEngine.Assets.resolve(url)
        #expect(assets.offline == url && assets.stream == url && assets.step == url)
        #expect(assets.all == [url])
    }

    @Test func sharedANEAssetServesOfflineAndStream() throws {
        let dir = try Self.directory(["p_ane_pal6.mlmodelc", "p_stream_pal6.mlmodelc", "p_offline_pal6.mlmodelc", "p_step_fp16.mlmodelc"])
        let assets = ParakeetEngine.Assets.resolve(dir.appending(path: "p_stream_pal6.mlmodelc"))
        #expect(assets.offline.lastPathComponent == "p_ane_pal6.mlmodelc")
        #expect(assets.stream.lastPathComponent == "p_ane_pal6.mlmodelc")
        #expect(assets.step.lastPathComponent == "p_step_fp16.mlmodelc")
        #expect(assets.all.count == 2)
    }

    /// Stream word times: token at frame f of a range starting at sample s → (s + 1280 f) / 16000 s; a word spans its
    /// first token's frame to its last token's frame + 80 ms; the last word stays open until the next one starts.
    @Test func streamWordTimesFromEmissionFrames() {
        var words = ParakeetEngine.WordAssembler()
        let hop1 = 70 * 1280  // decoded range starts after 70 frames of left context (5.6 s)
        words.add(piece: "▁Yes", frame: 0, offsetSamples: hop1)
        words.add(piece: ",", frame: 1, offsetSamples: hop1)
        #expect(words.takeCommitted().isEmpty)  // "Yes," may continue
        #expect(words.open == StreamWord(text: "Yes,", start: 5.6, end: 5.6 + 0.16))
        let hop2 = hop1 + 2 * 1280
        words.add(piece: nil, frame: 0, offsetSamples: hop2)  // special token: skipped
        words.add(piece: "▁I", frame: 1, offsetSamples: hop2)
        let done = words.takeCommitted()
        #expect(done.count == 1 && done[0].text == "Yes,")
        #expect(abs(done[0].start - 5.6) < 1e-9 && abs(done[0].end - 5.76) < 1e-9)
        var tail = words.openTail()
        tail.add(piece: "▁do", frame: 3, offsetSamples: hop2)
        tail.close()
        let guess = tail.takeCommitted()
        #expect(guess.map(\.text) == ["I", "do"])
        #expect(abs(guess[1].start - (5.76 + 0.24)) < 1e-9)
        #expect(words.open?.text == "I")  // the scratch tail does not touch the stream's words
        words.close()
        #expect(words.takeCommitted().map(\.text) == ["I"])
    }
}
