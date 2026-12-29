import Darwin
import Foundation

/// Core ML's on-disk program cache, `~/Library/Caches/<bundle ID or process name>/com.apple.e5rt.e5bundlecache`, and
/// the removal of the CPU bridge's programs from it once their functions run on the Neural Engine.
///
/// Why: a `cpuOnly` load writes a BNNS program with unpacked fp16 weights there (GigaAM 442 MB per bucket, Parakeet
/// 1.2 GB per function, ~6.5 GB after a first launch with the bridge), while a Neural-Engine load writes ~28 KB (its
/// programs live in the system cache). Core ML has no public option for the cache location or for skipping it
/// (macOS 26/27 SDK), and it never removes an entry itself, so the bridge's programs would stay for good (the files
/// are APFS-purgeable: the system purges them, ANE entries included, only when the disk is nearly full).
///
/// Layout (measured on macOS 27.0, 26A428; private, so everything below is checked and anything else is left alone):
/// `<OS build>/<key hash>/<hash>.bundle/<arch>.bundle/` (arch `H16G` on M4) holds `<arch>.e5` (metadata; a CPU program
/// records `input-file-path` = the resolved `<model>.mlmodelc/model.mil`, a Neural-Engine one leaves it empty) and one
/// directory per function with its segments: `<function>_bnns/bnns_program.bnnsir` (CPU), `<function>_ane` (+
/// `<function>_classic_cpu`) for a Neural-Engine load. Key hash dirs with only `model.milhash` are tiny and kept.
/// A bundle is written as `<hash>.tmp.<pid>_<n>.bundle` and renamed when complete; those are skipped.
///
/// A bundle is removed only when all of these hold (else it is kept, so a format change makes this a no-op):
/// every function directory in it has only `<function>_bnns` segments; every function is one of `functions`
/// (switched to, or recorded as compiled for, the Neural Engine); its metadata names this model; the cache holds a
/// `<function>_ane` segment for each of them; nothing in it changed in the last `minimumAge`.
///
/// Measured: removing a bundle under a live CPU model leaves that model working (same outputs); a later CPU load of
/// the function, in the same or a new process, recompiles it (~0.9 s for a GigaAM bucket) and writes it again; a
/// Neural-Engine load in a new process stays warm (0.23 s, same outputs). Left alone, the
/// bridge programs take 2.2 GB (GigaAM) and 3.7 GB (Parakeet).
enum CoreMLProgramCache {
    struct Removal: Sendable, Equatable {
        var bundles = 0
        var bytes: Int64 = 0
    }

    /// The cache of this process (Core ML keys it by bundle ID, or by process name for a command-line tool).
    static var directory: URL {
        URL.cachesDirectory.appending(path: Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName)
            .appending(path: "com.apple.e5rt.e5bundlecache")
    }

    /// Removes the CPU-only program bundles of `functions` of `model` (see the type for the rules).
    @discardableResult
    static func removeCPUPrograms(model: URL, functions: Set<String>, root: URL = directory,
                                  minimumAge: TimeInterval = 10) -> Removal {
        var removal = Removal()
        guard !functions.isEmpty else { return removal }
        for bundle in cpuOnlyBundles(in: root, model: model, functions: functions,
                                     changedBefore: Date.now.addingTimeInterval(-minimumAge)) {
            let bytes = allocatedSize(bundle)
            guard (try? FileManager.default.removeItem(at: bundle)) != nil else { continue }
            removal.bundles += 1
            removal.bytes += bytes
        }
        return removal
    }

    /// Program bundles under `root` that hold only CPU programs of `functions`, compiled from `model`, unchanged since
    /// `cutoff`, whose functions also have a Neural-Engine program in the cache.
    static func cpuOnlyBundles(in root: URL, model: URL, functions: Set<String>, changedBefore cutoff: Date) -> [URL] {
        let sources = sourceMarkers(model)
        var aneFunctions = Set<String>()
        var candidates: [(bundle: URL, functions: Set<String>)] = []
        for build in directories(root) {
            for key in directories(build) {
                // `<hash>.tmp.<pid>_<n>.bundle` is one being written (renamed when complete): never touched.
                for bundle in directories(key) where bundle.pathExtension == "bundle" && !bundle.lastPathComponent.contains(".tmp.") {
                    let archs = directories(bundle).filter { $0.pathExtension == "bundle" }
                    var names = Set<String>()
                    var cpuOnly = !archs.isEmpty
                    for arch in archs {
                        let functionDirs = directories(arch)
                        if functionDirs.isEmpty { cpuOnly = false }
                        for function in functionDirs {
                            let name = function.lastPathComponent
                            let segments = entries(function)
                            if segments.contains(name + "_ane") { aneFunctions.insert(name) }
                            if segments.isEmpty || !segments.allSatisfy({ $0 == name + "_bnns" }) { cpuOnly = false }
                            names.insert(name)
                        }
                    }
                    guard cpuOnly, names.isSubset(of: functions),
                          archs.allSatisfy({ metadata(of: $0, mentionsAnyOf: sources) }) else { continue }
                    candidates.append((bundle, names))
                }
            }
        }
        return candidates.filter { $0.functions.isSubset(of: aneFunctions) && lastChange($0.bundle) < cutoff }.map(\.bundle)
    }

    /// `<model>/model.mil` as Core ML records it (symlinks resolved, `/private/tmp` style), plus the other spellings.
    static func sourceMarkers(_ model: URL) -> [Data] {
        var paths: Set<String> = [model.standardizedFileURL.path, model.resolvingSymlinksInPath().path]
        if let resolved = realpath(model.path, nil) {
            paths.insert(String(cString: resolved))
            free(resolved)
        }
        return paths.map { Data(($0 + "/model.mil").utf8) }
    }

    /// The arch bundle has a small `.e5` metadata file that contains one of `markers`.
    private static func metadata(of arch: URL, mentionsAnyOf markers: [Data]) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(at: arch, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey])) ?? []
        return files.contains { file in
            guard file.pathExtension == "e5",
                  let values = try? file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
                  values.isRegularFile == true, (values.fileSize ?? .max) < 1 << 20,
                  let data = try? Data(contentsOf: file) else { return false }
            return markers.contains { data.range(of: $0) != nil }
        }
    }

    /// Subdirectories (not symlinks), sorted.
    private static func directories(_ url: URL) -> [URL] {
        let keys: Set<URLResourceKey> = [.isDirectoryKey, .isSymbolicLinkKey]
        let items = (try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: Array(keys))) ?? []
        return items.filter { item in
            guard let values = try? item.resourceValues(forKeys: keys) else { return false }
            return values.isDirectory == true && values.isSymbolicLink != true
        }.sorted { $0.path < $1.path }
    }

    private static func entries(_ url: URL) -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: url.path)) ?? []
    }

    /// Everything under `url` (not following symlinks).
    private static func contents(_ url: URL, keys: [URLResourceKey]) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(at: url, includingPropertiesForKeys: keys) else { return [] }
        return enumerator.compactMap { $0 as? URL }
    }

    static func allocatedSize(_ url: URL) -> Int64 {
        let keys: Set<URLResourceKey> = [.totalFileAllocatedSizeKey]
        return contents(url, keys: Array(keys)).reduce(0) { total, file in
            total + Int64((try? file.resourceValues(forKeys: keys))?.totalFileAllocatedSize ?? 0)
        }
    }

    /// Newest modification date of the bundle or anything in it (unreadable = now, i.e. kept).
    private static func lastChange(_ url: URL) -> Date {
        let keys: Set<URLResourceKey> = [.contentModificationDateKey]
        return ([url] + contents(url, keys: Array(keys))).reduce(Date.distantPast) { newest, file in
            max(newest, (try? file.resourceValues(forKeys: keys))?.contentModificationDate ?? .distantFuture)
        }
    }
}
