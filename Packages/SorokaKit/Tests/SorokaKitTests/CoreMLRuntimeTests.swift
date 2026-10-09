import CoreML
import Foundation
@testable import SorokaDelivery
@testable import SorokaInference
import Testing

/// Runtime selection, Core ML asset resolution, `CoreMLRunner` IO handling and per-runtime pack variants (no models).
@Suite struct CoreMLRuntimeTests {
    /// A pack an app up to 0.2.3 installed for Core AI holds only `.aimodel` files: the models layout finds none of the
    /// `.mlmodelc` paths routing names, so the pack counts as not installed until its Core ML variant replaces it.
    @Test func legacyCoreAIPackIsNotInstalledForRouting() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "soroka-runtime-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let relative = "gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc"
        let old = root.appending(path: "ru/gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.aimodel")
        try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
        #expect(ModelLayout.resolve(relative, root: root, packIDs: ["core", "ru", "en"]) == nil)
        // The Core ML variant swapped in (the whole pack directory).
        try FileManager.default.removeItem(at: root.appending(path: "ru"))
        try FileManager.default.createDirectory(at: root.appending(path: "ru").appending(path: relative), withIntermediateDirectories: true)
        #expect(ModelLayout.resolve(relative, root: root, packIDs: ["core", "ru", "en"])?.lastPathComponent
                == "gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc")
    }

    @Test func functionOrderIsNumeric() {
        let names = ["encoder_30s", "encoder_10s", "encoder_5s", "encoder_20s", "encoder_15s"]
        #expect(CoreMLRunner.orderedFunctions(names) == ["encoder_5s", "encoder_10s", "encoder_15s", "encoder_20s", "encoder_30s"])
        #expect(CoreMLRunner.orderedFunctions(["joint", "decoder"]) == ["decoder", "joint"])
        // Streaming windows first: captions and live partials wait for them.
        let parakeet = ["encoder_30s", "encoder_stream_560ms", "encoder_5s", "encoder_15s"]
        #expect(CoreMLRunner.orderedFunctions(parakeet) == ["encoder_stream_560ms", "encoder_5s", "encoder_15s", "encoder_30s"])
    }

    @Test func specializationPolicy() {
        let ane = MLComputeUnits.cpuAndNeuralEngine
        func policy(_ function: String, _ units: MLComputeUnits = .cpuAndNeuralEngine) -> CoreMLSpecialization {
            CoreMLSpecialization.policy(function: function, units: units, override: nil)
        }
        // Every Neural Engine load: the default strategy (a third to a half of the cold compile, same latency).
        for function in ["encoder_stream_560ms", "encoder_5s", "encoder_10s", "encoder_15s", "encoder_20s", "encoder_30s", "main"] {
            #expect(policy(function) == .standard, "\(function)")
            #expect(policy(function, .cpuAndGPU) == .standard, "\(function) on the GPU")
        }
        // CPU-only loads (steps, Silero, the CPU bridge): fast.
        for function in ["decoder", "joint", "encoder_5s", "encoder_30s", "main"] {
            #expect(policy(function, .cpuOnly) == .fastPrediction, "\(function) on the CPU")
        }
        // SOROKA_COREML_SPECIALIZATION overrides everything (A/B).
        #expect(CoreMLSpecialization.policy(function: "encoder_30s", units: ane, override: .fastPrediction) == .fastPrediction)
        #expect(CoreMLSpecialization.policy(function: "decoder", units: .cpuOnly, override: .standard) == .standard)
        #expect(CoreMLSpecialization(rawValue: "default") == .standard && CoreMLSpecialization(rawValue: "fast") == .fastPrediction)
    }

    @Test func compileLogKeyNamesTheSpecialization() {
        let url = URL(filePath: "/m/parakeet_unified_en/parakeet_unified_en_ane_pal6.mlmodelc")
        let ane = MLComputeUnits.cpuAndNeuralEngine
        // A default-strategy ANE program is marked, so programs compiled fast by earlier versions don't count as
        // compiled (the first launch after the change bridges on the CPU while the ANE recompiles).
        guard CoreMLSpecialization.override == nil else { return } // SOROKA_COREML_SPECIALIZATION set: one strategy
        for function in ["encoder_5s", "encoder_stream_560ms", "encoder_30s", "main"] {
            #expect(ANECompileLog.key(url: url, function: function, units: ane).hasSuffix("|default"), "\(function)")
        }
        #expect(ANECompileLog.key(url: url, function: "decoder", units: .cpuOnly)
            .hasSuffix(ProcessInfo.processInfo.operatingSystemVersionString))
    }

    @Test func computeUnits() {
        #expect(CoreMLRunner.units(.neuralEngine) == .cpuAndNeuralEngine)
        #expect(CoreMLRunner.units(.cpu) == .cpuOnly)
        #expect(CoreMLRunner.units(.gpu) == .cpuAndGPU)
        #expect(CoreMLRunner.units(nil) == .all)
    }

    static let encoderSpec = FunctionSpec(
        inputs: ["features": .init(shape: [1, 64, 499], scalar: .float16), "length": .init(shape: [1], scalar: .int32)],
        outputs: ["encoded": .init(shape: [1, 320, 125], scalar: .float16)])

    @Test func inputValidation() throws {
        let spec = Self.encoderSpec
        #expect(try spec.validate("features", shape: [1, 64, 499], model: "m") == .float16)
        #expect(try spec.validate("length", shape: [1], model: "m") == .int32)
        #expect(throws: (any Error).self) { try spec.validate("features", shape: [1, 64, 500], model: "m") }
        #expect(throws: (any Error).self) { try spec.validate("features", shape: [64, 499], model: "m") }
        #expect(throws: (any Error).self) { try spec.validate("audio", shape: [1, 576], model: "m") }
        // Dynamic dims (≤ 0) accept any size.
        let dynamic = FunctionSpec(inputs: ["x": .init(shape: [1, -1], scalar: .float32)], outputs: [:])
        #expect(try dynamic.validate("x", shape: [1, 1234], model: "m") == .float32)
    }

    @Test func ioBuffersConvertInputsAndPreallocateOutputs() throws {
        let io = try IOBuffers(spec: Self.encoderSpec, shapes: ["features": [1, 64, 499], "length": [1]], model: "m")
        var features = [Float](repeating: 0, count: 64 * 499)
        features[0] = 1.5
        features[64 * 499 - 1] = -0.25
        try io.write("features", features)
        try io.write("length", [123])
        let f = io.arrays["features"]!
        #expect(f.dataType == .float16 && f.shape == [1, 64, 499])
        #expect(CoreMLRunner.floats(from: f).first == 1.5 && CoreMLRunner.floats(from: f).last == -0.25)
        #expect(io.arrays["length"]!.dataType == .int32 && io.arrays["length"]![0].intValue == 123)
        let backing = io.options.outputBackings["encoded"] as? MLMultiArray
        #expect(backing?.shape == [1, 320, 125] && backing?.dataType == .float16)
        #expect(io.provider.featureNames == ["features", "length"])
        // A wrong shape is rejected before any array is made.
        #expect(throws: (any Error).self) {
            try IOBuffers(spec: Self.encoderSpec, shapes: ["features": [1, 64, 999], "length": [1]], model: "m")
        }
    }

    @Test func stridedOutputsAreGathered() throws {
        // [2, 3] values in rows padded to 4 elements (as ANE outputs can be).
        let storage = UnsafeMutablePointer<Float16>.allocate(capacity: 8)
        let values: [Float16] = [1, 2, 3, 99, 4, 5, 6, 99]
        for (i, v) in values.enumerated() { storage[i] = v }
        let array = try MLMultiArray(dataPointer: storage, shape: [2, 3], dataType: .float16, strides: [4, 1]) { $0.deallocate() }
        #expect(CoreMLRunner.floats(from: array) == [1, 2, 3, 4, 5, 6])
    }

    // MARK: - Pack variants

    static func variantPack() -> PackManifest.Pack {
        InstallPlanTests.pack("ru", version: "m1", languages: ["ru"], minApp: "0.2.1")
    }

    @Test func installablePackIsTheCoreMLVariant() throws {
        let pack = Self.variantPack()
        let coreML = try #require(pack.installable)
        #expect(coreML.version == "m1" && coreML.archive.size == 110 && coreML.files.map(\.path) == ["ru.mlmodelc"])
        #expect(coreML.addOns.isEmpty && coreML.runtimes == nil && coreML.id == "ru")
        #expect(coreML.minAppVersion == "0.2.1")
        // The legacy base itself is never installed by this app.
        var bare = pack
        bare.runtimes = nil
        #expect(bare.installable == nil)
    }

    @Test func manifestsWithAndWithoutVariantsDecode() throws {
        var legacyOnly = InstallPlanTests.pack("en")
        legacyOnly.runtimes = nil
        let manifest = PackManifest(created: "x", packs: [Self.variantPack(), legacyOnly])
        let data = try JSONEncoder().encode(manifest)
        let decoded = try JSONDecoder().decode(PackManifest.self, from: data)
        #expect(decoded == manifest)
        #expect(decoded.pack("en")?.runtimes == nil && decoded.installable("en") == nil)
        // The encoder leaves `runtimes` out when there are none (as manifests before 0.2.1); `addOns` is always written,
        // because apps up to 0.2.3 require it.
        let text = String(bytes: try JSONEncoder().encode(legacyOnly), encoding: .utf8) ?? ""
        #expect(!text.contains("runtimes") && text.contains("addOns"))
    }

    @Test func variantMinimumAppVersionGates() throws {
        var pack = Self.variantPack()
        pack.runtimes?["coreml"]?.minAppVersion = "0.3.0"
        let manifest = PackManifest(created: "", packs: [pack])
        let old = InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), appVersion: "0.2.5")
        #expect(old.steps.isEmpty && old.blocked == ["ru": "0.3.0"])
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), appVersion: "0.3.0")
            .steps.map(\.pack.version) == ["m1"])
        // A variant written without the key decodes with nil (then the pack's own minimum applies).
        let json = #"{"version":"m1","installedBytes":1,"files":[],"archive":{"compression":"none","size":0,"parts":[]}}"#
        #expect(try JSONDecoder().decode(PackManifest.Variant.self, from: Data(json.utf8)).minAppVersion == nil)
    }

    @Test func bundledCatalogDeclaresCoreMLFilesOnly() throws {
        let catalog = try PackCatalog.bundled()
        #expect(catalog.packs.map(\.id) == ["core", "ru", "en"])
        for pack in catalog.packs {
            #expect(pack.files.contains { $0.hasSuffix(".mlmodelc") }, "\(pack.id)")
            #expect(!pack.files.contains { $0.contains(".aimodel") }, "\(pack.id)")
            // Only apps with the Core ML runtime and step sessions can use them.
            #expect(pack.minAppVersion == "0.2.1", "\(pack.id)")
        }
    }
}
