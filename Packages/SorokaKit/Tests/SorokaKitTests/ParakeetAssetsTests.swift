import Foundation
import Testing
@testable import SorokaInference

@Suite struct ParakeetAssetsTests {
    let tmp = TemporaryDirectory("parakeet")

    func directory(_ files: [String]) throws -> URL {
        for file in files {
            try FileManager.default.createDirectory(at: tmp.appending(path: file), withIntermediateDirectories: true)
        }
        return tmp.url
    }

    @Test func aneAssetResolvesTheStepSibling() throws {
        let dir = try directory(["p_ane_pal6.mlmodelc", "p_step_fp16.mlmodelc"])
        let assets = ParakeetEngine.Assets.resolve(dir.appending(path: "p_ane_pal6.mlmodelc"))
        #expect(assets.encoder.lastPathComponent == "p_ane_pal6.mlmodelc")
        #expect(assets.step.lastPathComponent == "p_step_fp16.mlmodelc")
        #expect(assets.all.count == 2)
    }

    @Test func missingStepFallsBackToTheGivenAsset() throws {
        let dir = try directory(["p_ane_pal6.mlmodelc"])
        let url = dir.appending(path: "p_ane_pal6.mlmodelc")
        let assets = ParakeetEngine.Assets.resolve(url)
        #expect(assets.encoder == url && assets.step == url)
        #expect(assets.all == [url])
    }

    @Test func singleAssetServesEverything() {
        let url = URL(filePath: "/tmp/parakeet_unified_en_pal6.mlmodelc")
        let assets = ParakeetEngine.Assets.resolve(url)
        #expect(assets.encoder == url && assets.step == url)
        #expect(assets.all == [url])
    }
}
