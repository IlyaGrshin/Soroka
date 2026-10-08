import Foundation
@testable import SorokaInference
import Testing

/// Which bundles of Core ML's program cache the CPU bridge cleanup removes, on a fake cache tree laid out as measured
/// on macOS 27.0 (no models; see `CoreMLProgramCache`).
@Suite struct CoreMLProgramCacheTests {
    /// A temporary directory with a model (`gigaam.mlmodelc`), a symlink to its folder and an empty cache root.
    final class Fixture {
        let base: URL
        let model: URL
        let linkedModel: URL
        let step: URL
        let root: URL

        init() throws {
            let fm = FileManager.default
            base = fm.temporaryDirectory.appending(path: "e5cache-\(UUID().uuidString)")
            let models = base.appending(path: "models")
            model = models.appending(path: "gigaam.mlmodelc")
            step = models.appending(path: "gigaam_step.mlmodelc")
            try fm.createDirectory(at: model, withIntermediateDirectories: true)
            try fm.createDirectory(at: step, withIntermediateDirectories: true)
            try fm.createSymbolicLink(at: base.appending(path: "linked"), withDestinationURL: models)
            linkedModel = base.appending(path: "linked/gigaam.mlmodelc")
            root = base.appending(path: "Caches/app/com.apple.e5rt.e5bundlecache")
            try fm.createDirectory(at: root, withIntermediateDirectories: true)
        }

        deinit { try? FileManager.default.removeItem(at: base) }

        /// The path Core ML records for a CPU program (`realpath`: `/private/var/…`).
        func recorded(_ url: URL) -> String {
            guard let resolved = realpath(url.path, nil) else { return url.path }
            defer { free(resolved) }
            return String(cString: resolved) + "/model.mil"
        }

        /// `<build>/<key>/<name>.bundle/H16G.bundle/{H16G.e5, <function>/<segment>…}`, dated an hour ago unless `fresh`.
        @discardableResult
        func bundle(_ name: String, source: String?, functions: [String: [String]], fresh: Bool = false,
                    metadataFile: String = "H16G.e5") throws -> URL {
            let fm = FileManager.default
            let bundle = root.appending(path: "26A428/KEY\(name)/\(name).bundle")
            let arch = bundle.appending(path: "H16G.bundle")
            try fm.createDirectory(at: arch, withIntermediateDirectories: true)
            var metadata = Data("espressoc-version\0on-device-compilation\0".utf8)
            metadata.append(Data((source ?? "").utf8))
            metadata.append(Data("\0input-file-path\0".utf8))
            try metadata.write(to: arch.appending(path: metadataFile))
            for (function, segments) in functions {
                for segment in segments {
                    let dir = arch.appending(path: "\(function)/\(segment)")
                    try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                    try Data(repeating: 1, count: 4096).write(to: dir.appending(path: "bnns_program.bnnsir"))
                }
            }
            if !fresh {
                let old = Date.now.addingTimeInterval(-3600)
                for case let item as URL in fm.enumerator(at: bundle, includingPropertiesForKeys: nil)! {
                    try fm.setAttributes([.modificationDate: old], ofItemAtPath: item.path)
                }
                try fm.setAttributes([.modificationDate: old], ofItemAtPath: bundle.path)
            }
            return bundle
        }

        /// The Neural-Engine bundle of `function` (empty source, `_ane` + `_classic_cpu`).
        func aneBundle(_ name: String, function: String) throws {
            try bundle(name, source: nil, functions: [function: [function + "_ane", function + "_classic_cpu"]])
        }

        func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }
    }

    @Test func removesOnlyTheBridgeProgramsOfFunctionsOnTheNeuralEngine() throws {
        let f = try Fixture()
        let source = f.recorded(f.model)
        let cpu5 = try f.bundle("cpu5", source: source, functions: ["encoder_5s": ["encoder_5s_bnns"]])
        let cpu15 = try f.bundle("cpu15", source: source, functions: ["encoder_15s": ["encoder_15s_bnns"]])
        let cpu30 = try f.bundle("cpu30", source: source, functions: ["encoder_30s": ["encoder_30s_bnns"]])
        try f.aneBundle("ane5", function: "encoder_5s")
        try f.aneBundle("ane15", function: "encoder_15s")
        // Another model's CPU program with a matching function name (step models run on the CPU for good).
        let step = try f.bundle("step", source: f.recorded(f.step), functions: ["encoder_5s": ["encoder_5s_bnns"]])
        let decoder = try f.bundle("decoder", source: f.recorded(f.step), functions: ["decoder": ["decoder_bnns"]])

        // encoder_30s is still bridged (not in `functions`, no ANE program): kept.
        let removal = CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: ["encoder_5s", "encoder_15s"],
                                                           root: f.root)
        #expect(removal.bundles == 2)
        #expect(removal.bytes >= 2 * 4096)
        #expect(!f.exists(cpu5) && !f.exists(cpu15))
        #expect(f.exists(cpu30) && f.exists(step) && f.exists(decoder))
        // Neural-Engine bundles and the key directories stay.
        #expect(f.exists(f.root.appending(path: "26A428/KEYane5/ane5.bundle")))
        #expect(f.exists(f.root.appending(path: "26A428/KEYcpu5")))
        // Nothing left to do the second time.
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: ["encoder_5s", "encoder_15s"], root: f.root)
            == .init())
    }

    @Test func needsANEProgramForTheFunction() throws {
        let f = try Fixture()
        // Recorded as compiled, but no `encoder_5s_ane` segment anywhere: a CPU program may be what the ANE load got.
        let cpu = try f.bundle("cpu5", source: f.recorded(f.model), functions: ["encoder_5s": ["encoder_5s_bnns"]])
        try f.aneBundle("ane15", function: "encoder_15s")
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: ["encoder_5s"], root: f.root).bundles == 0)
        #expect(f.exists(cpu))
    }

    @Test func modelReachedThroughASymlinkMatchesTheResolvedPath() throws {
        let f = try Fixture()
        // Dev models are symlinks; Core ML records the resolved path.
        let cpu = try f.bundle("cpu5", source: f.recorded(f.model), functions: ["encoder_5s": ["encoder_5s_bnns"]])
        try f.aneBundle("ane5", function: "encoder_5s")
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.linkedModel, functions: ["encoder_5s"], root: f.root).bundles == 1)
        #expect(!f.exists(cpu))
    }

    @Test func unrecognizedBundlesAreKept() throws {
        let f = try Fixture()
        let source = f.recorded(f.model)
        try f.aneBundle("ane5", function: "encoder_5s")
        let bundles = [
            // An unknown segment next to the CPU one.
            try f.bundle("mixed", source: source, functions: ["encoder_5s": ["encoder_5s_bnns", "encoder_5s_gpu"]]),
            // A CPU program of the model that also holds a function outside the set.
            try f.bundle("two", source: source, functions: ["encoder_5s": ["encoder_5s_bnns"], "encoder": ["encoder_bnns"]]),
            // No source path in the metadata (format change).
            try f.bundle("nosource", source: nil, functions: ["encoder_5s": ["encoder_5s_bnns"]]),
            // Metadata under another name.
            try f.bundle("othermeta", source: source, functions: ["encoder_5s": ["encoder_5s_bnns"]], metadataFile: "meta.json"),
            // A function directory with nothing in it.
            try f.bundle("empty", source: source, functions: ["encoder_5s": []]),
            // Still being written by Core ML (renamed to `<hash>.bundle` when complete).
            try f.bundle("ABCD.tmp.68587_501517517824", source: source, functions: ["encoder_5s": ["encoder_5s_bnns"]]),
            // Written seconds ago (a load may still be writing it).
            try f.bundle("fresh", source: source, functions: ["encoder_5s": ["encoder_5s_bnns"]], fresh: true),
        ]
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: ["encoder_5s"], root: f.root).bundles == 0)
        #expect(bundles.allSatisfy(f.exists))
        // The fresh one goes once it is old enough.
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: ["encoder_5s"], root: f.root,
                                                    minimumAge: -60).bundles == 1)
    }

    @Test func missingCacheOrNoFunctionsIsANoOp() throws {
        let f = try Fixture()
        let missing = f.base.appending(path: "nothing/com.apple.e5rt.e5bundlecache")
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: ["encoder_5s"], root: missing) == .init())
        let cpu = try f.bundle("cpu5", source: f.recorded(f.model), functions: ["encoder_5s": ["encoder_5s_bnns"]])
        try f.aneBundle("ane5", function: "encoder_5s")
        #expect(CoreMLProgramCache.removeCPUPrograms(model: f.model, functions: [], root: f.root) == .init())
        #expect(f.exists(cpu))
    }

    @Test func cacheDirectoryIsPerProcess() {
        // A command-line tool (tests, bench) has no bundle ID: Core ML uses the process name.
        let path = CoreMLProgramCache.directory.path
        #expect(path.hasSuffix("/com.apple.e5rt.e5bundlecache"))
        #expect(path.hasPrefix(URL.cachesDirectory.path + "/"))
        #expect(path != URL.cachesDirectory.appending(path: "com.apple.e5rt.e5bundlecache").path)
    }
}
