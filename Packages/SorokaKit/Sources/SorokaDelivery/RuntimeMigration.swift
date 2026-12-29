import Foundation

/// Packs an older app installed for Core AI. Up to 0.2.3 the app installed every pack's legacy base files (`.aimodel`,
/// AOT `.aimodelc` add-ons) on macOS 27; Core AI was removed in 0.2.5, so to this app those packs hold no model
/// (routing finds no `.mlmodelc`) until their `coreml` variant replaces them. The variant has its own version, so the
/// move is an ordinary pack update (`InstallPlan.Step.Kind.update`): the new directory replaces `models/<pack>` in one
/// rename, which also deletes the old files. Core AI's specialization cache of this app is unused from the first launch
/// of 0.2.5 on (`coreAICacheDirectories`).
public enum RuntimeMigration {
    /// The pack holds Core AI files only: an older app installed its legacy base. Older records don't name the runtime,
    /// so it is read from the file list (a `coreml` variant always has `.mlmodelc` or, for TinyASR, `.tzf` entries).
    public static func isLegacy(_ entry: InstalledPacks.Entry) -> Bool {
        !entry.files.contains { $0.hasSuffix(".mlmodelc") || $0.hasSuffix(".tzf") }
    }

    /// Installed packs with Core AI files only, sorted.
    public static func legacyPacks(_ installed: InstalledPacks) -> [String] {
        installed.packs.values.filter(isLegacy).map(\.id).sorted()
    }

    /// The update steps that move those packs to their `coreml` variant (nothing else: no new packs, removals or updates
    /// of packs already on it). Empty when the manifest has no such variant; a variant for a newer app is `blocked`.
    public static func plan(manifest: PackManifest, installed: InstalledPacks, appVersion: String) -> InstallPlan {
        let ids = Set(legacyPacks(installed))
        guard !ids.isEmpty else { return InstallPlan() }
        let updates = PackAutoUpdate.plan(manifest: manifest, installed: installed, appVersion: appVersion)
        return InstallPlan(steps: updates.steps.filter { ids.contains($0.id) },
                           blocked: updates.blocked.filter { ids.contains($0.key) })
    }

    /// What Core AI left for the app `bundleID`, unused since 0.2.5: its specialization cache directories
    /// (`coreAICacheDirectories`) and the AOT load markers `<caches>/Soroka/aot-guard` (shared by Release and Dev).
    public static func coreAILeftovers(caches: URL, bundleID: String) -> [URL] {
        let guardMarkers = caches.appending(path: "Soroka/aot-guard")
        let markers = FileManager.default.fileExists(atPath: guardMarkers.path) ? [guardMarkers] : []
        return coreAICacheDirectories(caches: caches, bundleID: bundleID) + markers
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
