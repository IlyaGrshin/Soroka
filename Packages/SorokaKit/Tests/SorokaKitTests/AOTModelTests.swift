import CoreAI
import Foundation
import Testing
@testable import SorokaInference

@Suite struct AOTModelTests {
    /// `x.aimodel` (main.hash) + `x.h16g.aimodelc` (metadata.json with sourceHash) in a fresh directory.
    static func fixture(compiledHash: String? = nil) throws -> (asset: URL, compiled: URL, guardDir: URL) {
        let dir = FileManager.default.temporaryDirectory.appending(path: "aot-\(UUID().uuidString)")
        let asset = dir.appending(path: "x.aimodel")
        let compiled = dir.appending(path: "x.h16g.aimodelc")
        try FileManager.default.createDirectory(at: asset, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: compiled, withIntermediateDirectories: true)
        let hash = Data((0..<32).map { UInt8($0 * 7 & 0xff) })
        try hash.write(to: asset.appending(path: "main.hash"))
        let hex = compiledHash ?? hash.map { String(format: "%02X", $0) }.joined()
        try Data(#"{"sourceHash" : "\#(hex)"}"#.utf8).write(to: compiled.appending(path: "metadata.json"))
        return (asset, compiled, dir.appending(path: "guard"))
    }

    @available(macOS 27, *)
    static var ane: SpecializationOptions { SpecializationOptions(preferredComputeUnitKind: .neuralEngine) }

    @available(macOS 27, *)
    @Test func picksMatchingArchitectureForNeuralEngine() throws {
        let f = try Self.fixture()
        #expect(AOTModel.compiledURL(for: f.asset, options: Self.ane, architecture: "h16g", guardDirectory: f.guardDir) == f.compiled)
        #expect(AOTModel.compiledURL(for: f.asset, options: Self.ane, architecture: "h15g", guardDirectory: f.guardDir) == nil)
    }

    @available(macOS 27, *)
    @Test func onlyForNeuralEngineWithoutReshapes() throws {
        let f = try Self.fixture()
        let cpu = SpecializationOptions(preferredComputeUnitKind: .cpu)
        #expect(AOTModel.compiledURL(for: f.asset, options: cpu, architecture: "h16g", guardDirectory: f.guardDir) == nil)
        #expect(AOTModel.compiledURL(for: f.asset, options: .default, architecture: "h16g", guardDirectory: f.guardDir) == nil)
        var reshapes = Self.ane
        reshapes.expectFrequentReshapes = true
        #expect(AOTModel.compiledURL(for: f.asset, options: reshapes, architecture: "h16g", guardDirectory: f.guardDir) == nil)
    }

    @available(macOS 27, *)
    @Test func staleCompiledAssetIsIgnored() throws {
        let f = try Self.fixture(compiledHash: String(repeating: "AB", count: 32))
        #expect(AOTModel.compiledURL(for: f.asset, options: Self.ane, architecture: "h16g", guardDirectory: f.guardDir) == nil)
    }

    @available(macOS 27, *)
    @Test func repeatedUnfinishedLoadsDisableTheCompiledAsset() throws {
        let f = try Self.fixture()
        let guardFile = AOTModel.CrashGuard(directory: f.guardDir)
        let hash = try #require(AOTModel.sourceHash(ofCompiled: f.compiled))
        guardFile.begin(f.compiled, hash: hash)   // process died during the load (or the app was quit)
        #expect(AOTModel.compiledURL(for: f.asset, options: Self.ane, architecture: "h16g", guardDirectory: f.guardDir) == f.compiled)
        guardFile.begin(f.compiled, hash: hash)   // …again: treat as a crash
        #expect(AOTModel.compiledURL(for: f.asset, options: Self.ane, architecture: "h16g", guardDirectory: f.guardDir) == nil)
        guardFile.end(f.compiled, hash: hash)
        #expect(AOTModel.compiledURL(for: f.asset, options: Self.ane, architecture: "h16g", guardDirectory: f.guardDir) == f.compiled)
    }

    @available(macOS 27, *)
    @Test func gateSerializesSameKey() async throws {
        let key = SpecializationGate.Key(path: "/x-\(UUID())", options: Self.ane)
        let log = LogBox()
        async let a: Void = SpecializationGate.shared.serialized(key) {
            log.append("a+"); try await Task.sleep(for: .milliseconds(50)); log.append("a-")
        }
        try await Task.sleep(for: .milliseconds(10))
        async let b: Void = SpecializationGate.shared.serialized(key) { log.append("b+"); log.append("b-") }
        _ = try await (a, b)
        #expect(log.items == ["a+", "a-", "b+", "b-"])
    }

    @available(macOS 27, *)
    @Test func resultWithinTimeout() async throws {
        let fast = Task<Int, any Error> { 7 }
        #expect(try await CoreAIRunner.result(of: fast, within: .seconds(5)) == 7)
        let slow = Task<Int, any Error> { try await Task.sleep(for: .seconds(2)); return 1 }
        #expect(try await CoreAIRunner.result(of: slow, within: .milliseconds(20)) == nil)
        slow.cancel()
    }
}

final class LogBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func append(_ s: String) { lock.withLock { storage.append(s) } }
    var items: [String] { lock.withLock { storage } }
}
