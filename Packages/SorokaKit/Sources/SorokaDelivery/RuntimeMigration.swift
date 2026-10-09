import Foundation

/// Packs installed for another model runtime than the app now uses. Apps before Core ML everywhere installed the base
/// (Core AI) files of every pack on macOS 27; the app now runs Core ML there too and installs the `coreml` variants.
/// A variant has its own version, so the move is an ordinary pack update (`InstallPlan.Step.Kind.update`): the old
/// files stay in use (`ModelRuntime.coreAIFallback`) until the new directory replaces them in one rename, which also
/// removes the `.aimodel` files and AOT add-ons. Afterwards Core AI's specialization cache of this app is unused
/// (`coreAICacheDirectories`).
public enum RuntimeMigration {
    /// The runtime an installed pack's files are for: "coreml" when it holds `.mlmodelc` assets, nil (the base files,
    /// Core AI) otherwise. Older records don't name it, so it is read from the file list.
    public static func runtime(of entry: InstalledPacks.Entry) -> String? {
        entry.files.contains { $0.hasSuffix(".mlmodelc") } ? "coreml" : nil
    }

    /// Installed packs whose files are for another runtime than `runtime` ("coreml", nil = base), sorted.
    public static func packsToMigrate(installed: InstalledPacks, runtime: String?) -> [String] {
        installed.packs.values.filter { Self.runtime(of: $0) != runtime }.map(\.id).sorted()
    }

    /// The update steps that move those packs to `runtime`'s variant (nothing else: no new packs, removals or updates
    /// of packs already on it). Empty when the manifest has no such variant or this app version may not install it
    /// (then `blocked` names the pack).
    public static func plan(manifest: PackManifest, installed: InstalledPacks, appVersion: String,
                            runtime: String?) -> InstallPlan {
        let ids = Set(packsToMigrate(installed: installed, runtime: runtime))
        guard !ids.isEmpty else { return InstallPlan() }
        let architecture: String? = nil // add-ons are Core AI files; a migration never adds them
        let updates = PackAutoUpdate.plan(manifest: manifest, installed: installed, architecture: architecture,
                                          appVersion: appVersion, runtime: runtime)
        return InstallPlan(steps: updates.steps.filter { ids.contains($0.id) && $0.includesBase },
                           blocked: updates.blocked.filter { ids.contains($0.key) })
    }

    /// Core AI's on-disk specialization cache of the app `bundleID`: `<caches>/coreai-cache/<OS build>/<bundle ID>`
    /// for every OS build present. Only directories named exactly `bundleID`; the shared `tmp` and `sync`
    /// directories, other apps and the system ANE cache are never listed.
    public static func coreAICacheDirectories(caches: URL, bundleID: String) -> [URL] {
        guard !bundleID.isEmpty, !bundleID.contains("/"), bundleID != ".", bundleID != ".." else { return [] }
        let root = caches.appending(path: "coreai-cache")
        let fm = FileManager.default
        let builds = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
        return builds.filter { !["tmp", "sync"].contains($0.lastPathComponent) }
            .map { $0.appending(path: bundleID) }
            .filter { var isDirectory: ObjCBool = false
                return fm.fileExists(atPath: $0.path, isDirectory: &isDirectory) && isDirectory.boolValue }
            .sorted { $0.path < $1.path }
    }
}
