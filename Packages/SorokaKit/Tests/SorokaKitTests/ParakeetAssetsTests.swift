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
        let dir = try Self.directory(["p_stream_pal6.aimodel", "p_offline_pal6.aimodel", "p_step_fp16.aimodel"])
        let assets = ParakeetEngine.Assets.resolve(dir.appending(path: "p_stream_pal6.aimodel"))
        #expect(assets.stream.lastPathComponent == "p_stream_pal6.aimodel")
        #expect(assets.offline.lastPathComponent == "p_offline_pal6.aimodel")
        #expect(assets.step.lastPathComponent == "p_step_fp16.aimodel")
        #expect(assets.all.count == 3)
    }

    @Test func missingPartsFallBackToTheGivenAsset() throws {
        let dir = try Self.directory(["p_stream_pal6.aimodel", "p_step_fp16.aimodel"])
        let url = dir.appending(path: "p_stream_pal6.aimodel")
        let assets = ParakeetEngine.Assets.resolve(url)
        #expect(assets.offline == url)
        #expect(assets.step.lastPathComponent == "p_step_fp16.aimodel")
    }

    @Test func legacySingleAssetServesEverything() {
        let url = URL(filePath: "/tmp/parakeet_unified_en_pal6.aimodel")
        let assets = ParakeetEngine.Assets.resolve(url)
        #expect(assets.offline == url && assets.stream == url && assets.step == url)
        #expect(assets.all == [url])
    }
}
