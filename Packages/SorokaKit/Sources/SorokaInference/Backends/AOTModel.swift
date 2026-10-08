import CoreAI
import Foundation

/// Ahead-of-time compiled assets (`xcrun coreai-build compile … --preferred-compute neural-engine --architecture <arch>`,
/// see `Tools/aot_compile.sh`): `<name>.<arch>.aimodelc` next to `<name>.aimodel`.
///
/// Importing an `.aimodelc` into the specialization cache takes 0.1–1.2 s instead of the 2–120 s of on-device
/// (JIT) specialization (GigaAM rnnt pal6: 121 s → 1.2 s), with bit-identical outputs. Measured on macOS 27.0 (26A428):
/// - an `.aimodelc` built for another architecture throws `AIModelError.incompatibleCompiledAssetArchitecture` → JIT;
/// - one compiled for the Neural Engine but loaded with other options is re-specialized (slower than JIT) — so it is
///   used only for runners that prefer the Neural Engine;
/// - the `.aimodelc` holds ANE LLIR, not final ANE code: the first load on a device still runs ANECompilerService
///   (GigaAM: ~58 s when its cache is cold, 0.5–1.2 s when warm) — `CoreAIRunner(cpuBridgeAfter:)` covers that wait;
/// - `--preferred-compute none` puts small CPU models (Silero) on the GPU (MPSGraph) — no CPU AOT, CPU models stay JIT;
/// - a corrupted `.aimodelc` aborts the process (`std::bad_alloc`, nothing thrown) — hence `CrashGuard`;
/// - the cache import is an APFS clone of the `.aimodelc` (no extra disk on the same volume).
public enum AOTModel {
    /// The compiled counterpart of `url` usable with `options` on this device, or nil (→ JIT specialization).
    /// Requires: Neural-Engine runner without `expectFrequentReshapes`, an `.aimodelc` for this device's architecture
    /// whose `metadata.json` `sourceHash` matches the source asset's `main.hash` (i.e. built from this very `.aimodel`),
    /// no crash recorded while loading it, and `SOROKA_AOT` ≠ `0`.
    @available(macOS 27, *)
    public static func compiledURL(for url: URL, options: SpecializationOptions,
                                   architecture: String = AIModel.deviceArchitectureName,
                                   guardDirectory: URL = CrashGuard.defaultDirectory) -> URL? {
        guard ProcessInfo.processInfo.environment["SOROKA_AOT"] != "0",
              url.pathExtension == "aimodel",
              options.preferredComputeUnitKind == .neuralEngine, !options.expectFrequentReshapes else { return nil }
        let compiled = url.deletingPathExtension().appendingPathExtension("\(architecture).aimodelc")
        guard FileManager.default.fileExists(atPath: compiled.appending(path: "metadata.json").path),
              let built = sourceHash(ofCompiled: compiled) else { return nil }
        if let source = sourceHash(ofAsset: url), source != built { return nil }  // stale: asset re-converted
        guard !CrashGuard(directory: guardDirectory).crashed(compiled, hash: built) else { return nil }
        return compiled
    }

    /// `sourceHash` written by coreai-build into the `.aimodelc` (= hex of the source asset's `main.hash`).
    static func sourceHash(ofCompiled compiled: URL) -> String? {
        guard let data = try? Data(contentsOf: compiled.appending(path: "metadata.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return (json["sourceHash"] as? String)?.uppercased()
    }

    static func sourceHash(ofAsset url: URL) -> String? {
        guard let data = try? Data(contentsOf: url.appending(path: "main.hash")), !data.isEmpty else { return nil }
        return data.map { String(format: "%02X", $0) }.joined()
    }

    /// A marker file exists while an `.aimodelc` is being loaded and counts unfinished attempts; it is removed when a
    /// load ends (succeeded or threw). A load that never ended means the process died during it — a crash, or the app
    /// was quit mid-load — so this build of the `.aimodelc` is skipped only after `maxUnfinished` such attempts.
    public struct CrashGuard: Sendable {
        public static var defaultDirectory: URL { URL.cachesDirectory.appending(path: "Soroka/aot-guard") }
        public static let maxUnfinished = 2
        let directory: URL

        func marker(_ compiled: URL, hash: String) -> URL {
            directory.appending(path: "\(compiled.lastPathComponent)-\(hash.prefix(16)).loading")
        }
        func unfinished(_ compiled: URL, hash: String) -> Int {
            guard let data = FileManager.default.contents(atPath: marker(compiled, hash: hash).path) else { return 0 }
            return Int(String(decoding: data, as: UTF8.self)) ?? 1
        }
        func crashed(_ compiled: URL, hash: String) -> Bool {
            unfinished(compiled, hash: hash) >= Self.maxUnfinished
        }
        func begin(_ compiled: URL, hash: String) {
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let count = unfinished(compiled, hash: hash) + 1
            FileManager.default.createFile(atPath: marker(compiled, hash: hash).path, contents: Data("\(count)".utf8))
        }
        func end(_ compiled: URL, hash: String) {
            try? FileManager.default.removeItem(at: marker(compiled, hash: hash))
        }
    }
}

/// How a runner's model was obtained.
public enum ModelLoadSource: String, Sendable {
    /// `.aimodelc` already imported into the specialization cache.
    case aotCache
    /// `.aimodelc` imported now (first launch / after an OS update).
    case aot
    /// JIT specialization found in the cache.
    case cache
    /// Specialized on device now (slow: seconds to minutes for ANE assets).
    case jit
}

/// One model to specialize ahead of use (`CoreAIRunner.prewarm`).
public struct ModelPrewarmRequest: Sendable, Hashable {
    public var url: URL
    public var computeUnit: ComputeUnit?
    public var expectFrequentReshapes: Bool
    /// Functions to load (nil = all). Loading validates the cache entry; functions are released afterwards.
    public var only: Set<String>?

    public init(url: URL, computeUnit: ComputeUnit?, expectFrequentReshapes: Bool = false, only: Set<String>? = nil) {
        self.url = url
        self.computeUnit = computeUnit
        self.expectFrequentReshapes = expectFrequentReshapes
        self.only = only
    }

    @available(macOS 27, *)
    var options: SpecializationOptions {
        var options = computeUnit.map { SpecializationOptions(preferredComputeUnitKind: $0.coreAI) } ?? .default
        options.expectFrequentReshapes = expectFrequentReshapes
        return options
    }
}

/// Serializes loads of the same (asset, options): a runner created while a prewarm is specializing its asset waits
/// for it and then hits the cache, instead of running a second multi-GB specialization in parallel.
@available(macOS 27, *)
actor SpecializationGate {
    static let shared = SpecializationGate()
    struct Key: Hashable {
        // periphery:ignore - read through Hashable
        let path: String
        // periphery:ignore - read through Hashable
        let options: SpecializationOptions
    }
    private var running: [Key: Task<Void, Never>] = [:]

    func serialized<T: Sendable>(_ key: Key, _ body: @Sendable () async throws -> T) async throws -> T {
        while let previous = running[key] { await previous.value }
        let (stream, continuation) = AsyncStream<Void>.makeStream()
        running[key] = Task { for await _ in stream {} }
        defer {
            running[key] = nil
            continuation.finish()
        }
        return try await body()
    }
}
