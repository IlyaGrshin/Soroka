import Foundation
@testable import SorokaDelivery
import Testing

/// Moving packs installed for Core AI (apps before Core ML everywhere, macOS 27) to their `coreml` variant.
@Suite struct RuntimeMigrationTests {
    static func entry(_ id: String, version: String, files: [String]) -> InstalledPacks.Entry {
        InstalledPacks.Entry(id: id, version: version, installedBytes: 100, files: files)
    }

    /// A pack with base (Core AI) files `<id>/m.aimodel` and a `coreml` variant `<id>/m.mlmodelc`.
    static func pack(_ id: String, base: String = "b1", coreML: String? = "m1", variantMinApp: String? = nil) -> PackManifest.Pack {
        var pack = InstallPlanTests.pack(id, version: base, languages: id == "core" ? [] : [id], required: id == "core",
                                         addOns: ["h16g": "a1"])
        pack.files = [.init(path: "\(id)/m.aimodel", size: 100), .init(path: "\(id)/v.json", size: 1)]
        if let coreML {
            pack.runtimes = ["coreml": .init(version: coreML, installedBytes: 120,
                                             files: [.init(path: "\(id)/m.mlmodelc", size: 119), .init(path: "\(id)/v.json", size: 1)],
                                             archive: .init(size: 130, parts: [.init(path: "packs/\(coreML)/\(id).aea.000", size: 130, sha256: "")]),
                                             minAppVersion: variantMinApp)]
        }
        return pack
    }

    /// What an app before Core ML everywhere recorded on macOS 27: base files, with this Mac's add-on.
    static let oldInstall = InstalledPacks(packs: [
        "core": entry("core", version: "b1", files: ["core/m.aimodel", "core/v.json", "core/m.h16g.aimodelc"]),
        "ru": entry("ru", version: "b1", files: ["ru/m.aimodel", "ru/v.json"]),
    ])

    @Test func installedRuntimeIsReadFromTheFiles() {
        #expect(RuntimeMigration.runtime(of: Self.entry("ru", version: "b1", files: ["ru/m.aimodel", "ru/v.json"])) == nil)
        #expect(RuntimeMigration.runtime(of: Self.entry("ru", version: "m1", files: ["ru/m.mlmodelc", "ru/v.json"])) == "coreml")
        #expect(RuntimeMigration.packsToMigrate(installed: Self.oldInstall, runtime: "coreml") == ["core", "ru"])
        // The same install is current for the Core AI override, and nothing installed means nothing to move.
        #expect(RuntimeMigration.packsToMigrate(installed: Self.oldInstall, runtime: nil).isEmpty)
        #expect(RuntimeMigration.packsToMigrate(installed: InstalledPacks(), runtime: "coreml").isEmpty)
    }

    @Test func planUpdatesOnlyTheInstalledPacksToTheirVariant() {
        let manifest = PackManifest(created: "", packs: [Self.pack("core"), Self.pack("ru"), Self.pack("en")])
        let plan = RuntimeMigration.plan(manifest: manifest, installed: Self.oldInstall, appVersion: "0.2.4", runtime: "coreml")
        // Both installed packs, as updates (old files in use until the swap); English is not installed: not added.
        #expect(plan.steps.map(\.id) == ["core", "ru"])
        #expect(plan.steps.allSatisfy { $0.kind == .update && $0.includesBase && $0.addOn == nil })
        #expect(plan.steps.map(\.pack.version) == ["m1", "m1"])
        #expect(plan.steps.flatMap { $0.pack.files.map(\.path) }.allSatisfy { !$0.hasSuffix(".aimodel") })
        #expect(plan.removals.isEmpty && plan.blocked.isEmpty)
        #expect(plan.downloadBytes == 260)
        // The same plan through the background updater (an ordinary version change).
        let background = PackAutoUpdate.plan(manifest: manifest, installed: Self.oldInstall, architecture: nil,
                                             appVersion: "0.2.4", runtime: "coreml")
        #expect(background.steps.map(\.id) == ["core", "ru"])
    }

    @Test func partlyMigratedInstallMovesTheRest() {
        var installed = Self.oldInstall
        installed.packs["core"] = Self.entry("core", version: "m1", files: ["core/m.mlmodelc", "core/v.json"])
        let manifest = PackManifest(created: "", packs: [Self.pack("core"), Self.pack("ru")])
        #expect(RuntimeMigration.packsToMigrate(installed: installed, runtime: "coreml") == ["ru"])
        #expect(RuntimeMigration.plan(manifest: manifest, installed: installed, appVersion: "0.2.4", runtime: "coreml")
            .steps.map(\.id) == ["ru"])
        // Everything moved: nothing to do.
        installed.packs["ru"] = Self.entry("ru", version: "m1", files: ["ru/m.mlmodelc", "ru/v.json"])
        #expect(RuntimeMigration.plan(manifest: manifest, installed: installed, appVersion: "0.2.4", runtime: "coreml").isEmpty)
    }

    @Test func noVariantOrTooOldAppKeepsTheOldFiles() {
        // A manifest without the variant: nothing to download (the Core AI fallback keeps serving).
        let bare = PackManifest(created: "", packs: [Self.pack("core", coreML: nil), Self.pack("ru", coreML: nil)])
        #expect(RuntimeMigration.plan(manifest: bare, installed: Self.oldInstall, appVersion: "0.2.4", runtime: "coreml").isEmpty)
        // A variant for a newer app: blocked, not downloaded.
        let newer = PackManifest(created: "", packs: [Self.pack("core"), Self.pack("ru", variantMinApp: "9.0.0")])
        let plan = RuntimeMigration.plan(manifest: newer, installed: Self.oldInstall, appVersion: "0.2.4", runtime: "coreml")
        #expect(plan.steps.map(\.id) == ["core"] && plan.blocked == ["ru": "9.0.0"])
    }

    @Test func swapReplacesTheOldPackDirectoryWithTheVariant() throws {
        let fm = FileManager.default
        let models = fm.temporaryDirectory.appending(path: "soroka-migration-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: models) }
        // Installed by the older app: Core AI asset, its AOT add-on, a shared file.
        for path in ["ru/ru/m.aimodel/x", "ru/ru/m.h16g.aimodelc/x", "ru/ru/v.json"] {
            try fm.createDirectory(at: models.appending(path: path).deletingLastPathComponent(), withIntermediateDirectories: true)
            fm.createFile(atPath: models.appending(path: path).path, contents: Data("old".utf8))
        }
        // The extracted variant.
        let stage = models.appending(path: ".staging/ru-new")
        for path in ["ru/m.mlmodelc/x", "ru/v.json"] {
            try fm.createDirectory(at: stage.appending(path: path).deletingLastPathComponent(), withIntermediateDirectories: true)
            fm.createFile(atPath: stage.appending(path: path).path, contents: Data("new".utf8))
        }
        let manifest = PackManifest(created: "", packs: [Self.pack("ru")])
        let step = try #require(RuntimeMigration.plan(manifest: manifest, installed: Self.oldInstall, appVersion: "0.2.4",
                                                      runtime: "coreml").steps.first)
        try ModelDownloader.swap(step, stage: stage, models: models)
        #expect(fm.fileExists(atPath: models.appending(path: "ru/ru/m.mlmodelc/x").path))
        #expect(!fm.fileExists(atPath: models.appending(path: "ru/ru/m.aimodel").path))
        #expect(!fm.fileExists(atPath: models.appending(path: "ru/ru/m.h16g.aimodelc").path))
        #expect(try String(contentsOf: models.appending(path: "ru/ru/v.json"), encoding: .utf8) == "new")
    }

    @Test func coreAICacheDirectoriesAreOnlyThisBundleID() throws {
        let fm = FileManager.default
        let caches = fm.temporaryDirectory.appending(path: "soroka-caches-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: caches) }
        for path in ["26A428/com.grshn.soroka", "26A428/com.grshn.soroka.dev", "26A428/other.app", "27A100/com.grshn.soroka",
                     "tmp/com.grshn.soroka", "sync/26A428"] {
            try fm.createDirectory(at: caches.appending(path: "coreai-cache/\(path)"), withIntermediateDirectories: true)
        }
        fm.createFile(atPath: caches.appending(path: "coreai-cache/27B1/com.grshn.soroka").path, contents: Data()) // a file, not a cache
        let found = RuntimeMigration.coreAICacheDirectories(caches: caches, bundleID: "com.grshn.soroka")
        #expect(found.map { $0.pathComponents.suffix(2).joined(separator: "/") } == ["26A428/com.grshn.soroka", "27A100/com.grshn.soroka"])
        #expect(RuntimeMigration.coreAICacheDirectories(caches: caches, bundleID: "com.grshn.soroka.dev").count == 1)
        for bad in ["", ".", "..", "a/b"] {
            #expect(RuntimeMigration.coreAICacheDirectories(caches: caches, bundleID: bad).isEmpty)
        }
        #expect(RuntimeMigration.coreAICacheDirectories(caches: caches.appending(path: "none"), bundleID: "com.grshn.soroka").isEmpty)
    }
}
