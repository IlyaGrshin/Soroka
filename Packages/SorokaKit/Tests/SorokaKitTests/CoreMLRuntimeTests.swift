import CoreML
import Foundation
@testable import SorokaDelivery
@testable import SorokaInference
import Testing

/// Runtime selection, Core ML asset resolution, `CoreMLRunner` IO handling and per-runtime pack variants (no models).
@Suite struct CoreMLRuntimeTests {
    @Test func runtimeSelection() {
        // Core AI only where it is native (macOS 27); Core ML everywhere; no request = native.
        #expect(ModelRuntime.resolve(requested: nil, native: .coreAI) == .coreAI)
        #expect(ModelRuntime.resolve(requested: .coreML, native: .coreAI) == .coreML)
        #expect(ModelRuntime.resolve(requested: nil, native: .coreML) == .coreML)
        #expect(ModelRuntime.resolve(requested: .coreAI, native: .coreML) == .coreML)
        #expect(ModelRuntime.Kind(rawValue: "coreml") == .coreML && ModelRuntime.Kind(rawValue: "coreai") == .coreAI)
    }

    @Test func assetResolution() {
        let aimodel = URL(filePath: "/m/gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.aimodel")
        let mlmodelc = URL(filePath: "/m/gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc")
        // Core AI runtime: unchanged.
        #expect(ModelRuntime.asset(for: aimodel, runtime: .coreAI) == aimodel)
        // Core ML (macOS 26, or forced on 27): always the sibling, present or not (missing = not installed).
        #expect(ModelRuntime.asset(for: aimodel, runtime: .coreML) == mlmodelc)
        // Other files are never mapped.
        let f32 = URL(filePath: "/m/smart_turn/mel_filters.f32")
        #expect(ModelRuntime.asset(for: f32, runtime: .coreML) == f32)

        let relative = "gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.aimodel"
        let sibling = "gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc"
        #expect(ModelRuntime.candidates(relative, runtime: .coreAI) == [relative])
        #expect(ModelRuntime.candidates(relative, runtime: .coreML) == [sibling])
        #expect(ModelRuntime.candidates("x/vocab.json", runtime: .coreML) == ["x/vocab.json"])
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
        // Where latency is felt: streaming windows, the 5 s bucket, single-function models, everything on the CPU.
        for function in ["encoder_stream_560ms", "encoder_5s", "main"] {
            #expect(policy(function) == .fastPrediction, "\(function)")
        }
        for function in ["decoder", "joint", "encoder_30s", "main"] {
            #expect(policy(function, .cpuOnly) == .fastPrediction, "\(function) on the CPU")
        }
        // Longer buckets compile with the default strategy (a third to a half of the cold compile).
        for function in ["encoder_10s", "encoder_15s", "encoder_20s", "encoder_30s"] {
            #expect(policy(function) == .standard, "\(function)")
        }
        // SOROKA_COREML_SPECIALIZATION overrides everything (A/B).
        #expect(CoreMLSpecialization.policy(function: "encoder_30s", units: ane, override: .fastPrediction) == .fastPrediction)
        #expect(CoreMLSpecialization.policy(function: "decoder", units: .cpuOnly, override: .standard) == .standard)
        #expect(CoreMLSpecialization(rawValue: "default") == .standard && CoreMLSpecialization(rawValue: "fast") == .fastPrediction)

        #expect(CoreMLSpecialization.bucketSeconds("encoder_15s") == 15)
        #expect(CoreMLSpecialization.bucketSeconds("encoder_stream_560ms") == nil)
        #expect(CoreMLSpecialization.bucketSeconds("main") == nil && CoreMLSpecialization.bucketSeconds("decoder") == nil)
    }

    @Test func compileLogKeyNamesTheSpecialization() {
        let url = URL(filePath: "/m/parakeet_unified_en/parakeet_unified_en_ane_pal6.mlmodelc")
        let ane = MLComputeUnits.cpuAndNeuralEngine
        // A fast function keeps the key written before the per-function policy (no suffix); a default one is marked.
        let fast = ANECompileLog.key(url: url, function: "encoder_5s", units: ane)
        let standard = ANECompileLog.key(url: url, function: "encoder_30s", units: ane)
        guard CoreMLSpecialization.override == nil else { return } // SOROKA_COREML_SPECIALIZATION set: one strategy
        #expect(fast.hasSuffix(ProcessInfo.processInfo.operatingSystemVersionString))
        #expect(standard.hasSuffix("|default"))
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
        let coreML = PackManifest.Variant(version: "m1", installedBytes: 180,
                                          files: [.init(path: "gigaam_v3_e2e_rnnt/x.mlmodelc", size: 180)],
                                          archive: .init(size: 190, parts: [.init(path: "packs/m1/ru.aea.000", size: 190, sha256: "")]))
        var pack = InstallPlanTests.pack("ru", languages: ["ru"], addOns: ["h16g": "a1"])
        pack.runtimes = ["coreml": coreML]
        return pack
    }

    @Test func packVariantReplacesFilesForItsRuntime() {
        let pack = Self.variantPack()
        #expect(pack.resolved(for: nil) == pack)
        #expect(pack.resolved(for: "other") == pack)
        let coreML = pack.resolved(for: "coreml")
        #expect(coreML.version == "m1" && coreML.archive.size == 190 && coreML.files.map(\.path) == ["gigaam_v3_e2e_rnnt/x.mlmodelc"])
        #expect(coreML.addOns.isEmpty && coreML.runtimes == nil && coreML.id == "ru")
    }

    @Test func planInstallsTheRuntimeVariant() {
        let manifest = PackManifest(created: "", packs: [InstallPlanTests.pack("core", required: true), Self.variantPack()])
        let plan = InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), architecture: nil,
                                       appVersion: "0.2.0", runtime: "coreml")
        #expect(plan.steps.map(\.id) == ["core", "ru"])
        #expect(plan.steps[1].pack.version == "m1" && plan.steps[1].addOn == nil)
        #expect(plan.downloadBytes == 110 + 190)
        // The Core AI copy installed earlier is replaced (other version), and back.
        let installed = InstalledPacks(packs: ["core": .init(id: "core", version: "v1", installedBytes: 100, files: []),
                                               "ru": .init(id: "ru", version: "v1", installedBytes: 100, files: [])])
        let update = InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: installed, architecture: nil,
                                         appVersion: "0.2.0", runtime: "coreml")
        #expect(update.steps.map(\.id) == ["ru"] && update.steps[0].kind == .update)
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: installed, architecture: nil,
                                    appVersion: "0.2.0").isEmpty)
    }

    @Test func manifestsWithAndWithoutVariantsDecode() throws {
        let manifest = PackManifest(created: "x", packs: [Self.variantPack(), InstallPlanTests.pack("en")])
        let data = try JSONEncoder().encode(manifest)
        let decoded = try JSONDecoder().decode(PackManifest.self, from: data)
        #expect(decoded == manifest)
        #expect(decoded.pack("en")?.runtimes == nil)
        // Older manifests (no key) decode; the encoder leaves the key out when there are no variants.
        #expect(String(bytes: try JSONEncoder().encode(InstallPlanTests.pack("en")), encoding: .utf8)?.contains("runtimes") == false)
    }

    @Test func variantMinimumAppVersionGatesOnlyItsRuntime() throws {
        var pack = Self.variantPack()
        pack.runtimes?["coreml"]?.minAppVersion = "0.3.0"
        #expect(pack.resolved(for: "coreml").minAppVersion == "0.3.0")
        #expect(pack.resolved(for: nil).minAppVersion == pack.minAppVersion)
        let manifest = PackManifest(created: "", packs: [pack])
        let old = InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), architecture: nil,
                                      appVersion: "0.2.0", runtime: "coreml")
        #expect(old.steps.isEmpty && old.blocked == ["ru": "0.3.0"])
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), architecture: nil,
                                    appVersion: "0.2.0").steps.map(\.id) == ["ru"])
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), architecture: nil,
                                    appVersion: "0.3.0", runtime: "coreml").steps.map(\.pack.version) == ["m1"])
        #expect(manifest.pack("ru", runtime: "coreml")?.version == "m1" && manifest.pack("ru", runtime: nil)?.version == pack.version)
        // A variant written without the key (part 1 manifests) decodes with nil.
        let json = #"{"version":"m1","installedBytes":1,"files":[],"archive":{"compression":"none","size":0,"parts":[]}}"#
        #expect(try JSONDecoder().decode(PackManifest.Variant.self, from: Data(json.utf8)).minAppVersion == nil)
    }

    @Test func specForRuntimeTakesTheVariantFiles() {
        var spec = PackSpec(id: "en", title: "EN", minAppVersion: "0.1.0", approxBytes: 100, files: ["a/*.aimodel", "a/v.json"],
                            exclude: ["*_fp32*"])
        spec.runtimes = ["coreml": .init(files: ["a/x.mlmodelc", "a/v.json"], approxBytes: 90, minAppVersion: "0.3.0")]
        let coreML = spec.forRuntime("coreml")
        #expect(coreML.files == ["a/x.mlmodelc", "a/v.json"] && coreML.exclude == nil && coreML.approxBytes == 90)
        #expect(coreML.minAppVersion == "0.3.0" && coreML.runtimes == nil)
        let base = spec.forRuntime(nil)
        #expect(base.files == spec.files && base.exclude == spec.exclude && base.approxBytes == 100 && base.runtimes == nil)
        #expect(spec.forRuntime("other").files == spec.files)
        spec.runtimes?["coreml"]?.approxBytes = nil
        spec.runtimes?["coreml"]?.minAppVersion = nil
        #expect(spec.forRuntime("coreml").approxBytes == 100 && spec.forRuntime("coreml").minAppVersion == "0.1.0")
    }

    @Test func bundledCatalogDeclaresCoreMLVariantsForEveryPack() throws {
        let catalog = try PackCatalog.bundled()
        #expect(catalog.packs.map(\.id) == ["core", "ru", "en"])
        for pack in catalog.packs {
            let coreML = try #require(pack.runtimes?["coreml"], "\(pack.id)")
            // Same layout: each literal Core AI asset has its .mlmodelc sibling, every other file is shared, no .aimodel.
            let siblings = pack.files.filter { $0.hasSuffix(".aimodel") && !$0.contains("*") }
                .map { String($0.dropLast("aimodel".count)) + "mlmodelc" }
            #expect(Set(siblings).isSubset(of: Set(coreML.files)), "\(pack.id)")
            #expect(coreML.files.allSatisfy { $0.hasSuffix(".mlmodelc") || pack.files.contains($0) }, "\(pack.id)")
            #expect(coreML.files.contains { $0.hasSuffix(".mlmodelc") } && !coreML.files.contains { $0.hasSuffix(".aimodel") })
            // Only apps with the Core ML runtime and step sessions can use them.
            #expect(coreML.minAppVersion == "0.2.1", "\(pack.id)")
        }
    }
}
