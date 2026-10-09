import Foundation
@testable import SorokaDelivery
import Testing

/// Moving packs an app up to 0.2.3 installed for Core AI (macOS 27) to their `coreml` variant (Core AI removed in 0.2.5).
@Suite struct RuntimeMigrationTests {
    static func entry(_ id: String, version: String, files: [String]) -> InstalledPacks.Entry {
        InstalledPacks.Entry(id: id, version: version, installedBytes: 100, files: files)
    }

    /// A manifest pack: legacy base (Core AI) `<id>/m.aimodel` version `b1`, `coreml` variant `<id>/m.mlmodelc`.
    static func pack(_ id: String, coreML: String? = "m1", variantMinApp: String? = "0.2.1") -> PackManifest.Pack {
        var pack = InstallPlanTests.pack(id, version: coreML ?? "x", languages: id == "core" ? [] : [id], required: id == "core")
        pack.version = "b1"
        pack.files = [.init(path: "\(id)/m.aimodel", size: 100), .init(path: "\(id)/v.json", size: 1)]
        if let coreML {
            pack.runtimes = ["coreml": .init(version: coreML, installedBytes: 120,
                                             files: [.init(path: "\(id)/m.mlmodelc", size: 119), .init(path: "\(id)/v.json", size: 1)],
                                             archive: .init(size: 130, parts: [.init(path: "packs/\(coreML)/\(id).coreml.aea.000", size: 130, sha256: "")]),
                                             minAppVersion: variantMinApp)]
        } else {
            pack.runtimes = nil
        }
        return pack
    }

    /// What an app up to 0.2.3 recorded on macOS 27: base files, here with an AOT add-on file of this Mac.
    static let oldInstall = InstalledPacks(packs: [
        "core": entry("core", version: "b1", files: ["core/m.aimodel", "core/v.json", "core/m.h16g.aimodelc"]),
        "ru": entry("ru", version: "b1", files: ["ru/m.aimodel", "ru/v.json"]),
    ])

    @Test func legacyPacksAreReadFromTheFiles() {
        #expect(RuntimeMigration.isLegacy(Self.entry("ru", version: "b1", files: ["ru/m.aimodel", "ru/v.json"])))
        #expect(!RuntimeMigration.isLegacy(Self.entry("ru", version: "m1", files: ["ru/m.mlmodelc", "ru/v.json"])))
        #expect(RuntimeMigration.legacyPacks(Self.oldInstall) == ["core", "ru"])
        #expect(RuntimeMigration.legacyPacks(InstalledPacks()).isEmpty)
    }

    /// A record written by an app before 0.2.5 (with the add-on keys) still decodes.
    @Test func oldRecordWithAddOnKeysDecodes() throws {
        let json = #"{"packs":{"ru":{"id":"ru","version":"b1","addOn":"h16g","addOnVersion":"a1","installedBytes":5,"#
            + #""files":["ru/m.aimodel","ru/m.h16g.aimodelc"],"installedAt":"2026-10-08T10:00:00Z"}}}"#
        let models = FileManager.default.temporaryDirectory.appending(path: "soroka-record-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: models) }
        try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        try Data(json.utf8).write(to: models.appending(path: InstalledPacks.fileName))
        let record = InstalledPacks.load(from: models)
        #expect(record.packs["ru"]?.version == "b1" && RuntimeMigration.legacyPacks(record) == ["ru"])
    }

    @Test func planUpdatesOnlyTheInstalledPacksToTheirVariant() {
        let manifest = PackManifest(created: "", packs: [Self.pack("core"), Self.pack("ru"), Self.pack("en")])
        let plan = RuntimeMigration.plan(manifest: manifest, installed: Self.oldInstall, appVersion: "0.2.5")
        // Both installed packs, as updates (the new directory replaces the old one); English is not installed: not added.
        #expect(plan.steps.map(\.id) == ["core", "ru"])
        #expect(plan.steps.allSatisfy { $0.kind == .update })
        #expect(plan.steps.map(\.pack.version) == ["m1", "m1"])
        #expect(plan.steps.flatMap { $0.pack.files.map(\.path) }.allSatisfy { !$0.hasSuffix(".aimodel") })
        #expect(plan.removals.isEmpty && plan.blocked.isEmpty)
        #expect(plan.downloadBytes == 260)
        // The same plan through the background updater and a normal apply of the selection (an ordinary update).
        #expect(PackAutoUpdate.plan(manifest: manifest, installed: Self.oldInstall, appVersion: "0.2.5").steps.map(\.id) == ["core", "ru"])
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: Self.oldInstall, appVersion: "0.2.5")
            .steps.map(\.id) == ["core", "ru"])
    }

    @Test func partlyMigratedInstallMovesTheRest() {
        var installed = Self.oldInstall
        installed.packs["core"] = Self.entry("core", version: "m1", files: ["core/m.mlmodelc", "core/v.json"])
        let manifest = PackManifest(created: "", packs: [Self.pack("core"), Self.pack("ru")])
        #expect(RuntimeMigration.legacyPacks(installed) == ["ru"])
        #expect(RuntimeMigration.plan(manifest: manifest, installed: installed, appVersion: "0.2.5").steps.map(\.id) == ["ru"])
        // Everything moved: nothing to do.
        installed.packs["ru"] = Self.entry("ru", version: "m1", files: ["ru/m.mlmodelc", "ru/v.json"])
        #expect(RuntimeMigration.plan(manifest: manifest, installed: installed, appVersion: "0.2.5").isEmpty)
    }

    @Test func noVariantOrTooOldAppDownloadsNothing() {
        // A manifest without the variant: nothing to download (the pack stays not installed for this app).
        let bare = PackManifest(created: "", packs: [Self.pack("core", coreML: nil), Self.pack("ru", coreML: nil)])
        #expect(RuntimeMigration.plan(manifest: bare, installed: Self.oldInstall, appVersion: "0.2.5").isEmpty)
        // A variant for a newer app: blocked, not downloaded.
        let newer = PackManifest(created: "", packs: [Self.pack("core"), Self.pack("ru", variantMinApp: "9.0.0")])
        let plan = RuntimeMigration.plan(manifest: newer, installed: Self.oldInstall, appVersion: "0.2.5")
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
        let step = try #require(RuntimeMigration.plan(manifest: manifest, installed: Self.oldInstall, appVersion: "0.2.5").steps.first)
        try ModelDownloader.swap(step, stage: stage, models: models)
        #expect(fm.fileExists(atPath: models.appending(path: "ru/ru/m.mlmodelc/x").path))
        #expect(!fm.fileExists(atPath: models.appending(path: "ru/ru/m.aimodel").path))
        #expect(!fm.fileExists(atPath: models.appending(path: "ru/ru/m.h16g.aimodelc").path))
        #expect(try String(contentsOf: models.appending(path: "ru/ru/v.json"), encoding: .utf8) == "new")
    }

    @Test func coreAILeftoversAreOnlyThisBundleIDAndTheAOTMarkers() throws {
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
        // The AOT load markers join the list once they exist.
        #expect(RuntimeMigration.coreAILeftovers(caches: caches, bundleID: "com.grshn.soroka").count == 2)
        try fm.createDirectory(at: caches.appending(path: "Soroka/aot-guard"), withIntermediateDirectories: true)
        let leftovers = RuntimeMigration.coreAILeftovers(caches: caches, bundleID: "com.grshn.soroka")
        #expect(leftovers.count == 3 && leftovers.last?.lastPathComponent == "aot-guard")
        #expect(!fm.fileExists(atPath: caches.appending(path: "Soroka/models").path)) // nothing else under Soroka/
    }
}
