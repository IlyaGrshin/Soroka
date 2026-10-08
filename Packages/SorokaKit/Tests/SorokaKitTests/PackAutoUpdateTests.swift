import Foundation
import Synchronization
import Testing
@testable import SorokaDelivery

/// Background pack updates: when to check, what to update, when to download, pause and swap (no host, no models),
/// plus the downloader's swap gate and the refused-network mapping against the mock host.
@Suite struct PackAutoUpdateTests {
    typealias Auto = PackAutoUpdate

    static let now = Date(timeIntervalSince1970: 1_800_000_000)

    static func entry(_ id: String, _ version: String, addOn: String? = nil, addOnVersion: String? = nil) -> InstalledPacks.Entry {
        .init(id: id, version: version, addOn: addOn, addOnVersion: addOnVersion, installedBytes: 100, files: [])
    }

    static func manifest(core: String = "v1", ru: String = "v1", en: String = "v1", ruMinApp: String = "0.1.0") -> PackManifest {
        PackManifest(created: "", packs: [
            InstallPlanTests.pack("core", version: core, required: true),
            InstallPlanTests.pack("ru", version: ru, languages: ["ru"], minApp: ruMinApp),
            InstallPlanTests.pack("en", version: en, languages: ["en"]),
        ])
    }

    static let installed = InstalledPacks(packs: ["core": entry("core", "v1"), "ru": entry("ru", "v1")])

    static func plan(_ manifest: PackManifest, installed: InstalledPacks = installed, appVersion: String = "0.2.1",
                     runtime: String? = nil, architecture: String? = nil) -> InstallPlan {
        Auto.plan(manifest: manifest, installed: installed, architecture: architecture, appVersion: appVersion, runtime: runtime)
    }

    // MARK: Schedule

    @Test func scheduleChecksAfterLaunchDailyAndOnWake() {
        let schedule = Auto.Schedule()
        let now = Self.now
        #expect(schedule.isDue(.launch, lastCheck: nil, now: now))
        #expect(!schedule.isDue(.launch, lastCheck: now - 1_800, now: now))   // relaunched within the hour
        #expect(schedule.isDue(.launch, lastCheck: now - 7_200, now: now))
        #expect(!schedule.isDue(.timer, lastCheck: now - 7_200, now: now))
        #expect(!schedule.isDue(.wake, lastCheck: now - 80_000, now: now))
        #expect(schedule.isDue(.timer, lastCheck: now - 86_400, now: now))
        #expect(schedule.isDue(.wake, lastCheck: now - 90_000, now: now))
        #expect(schedule.isDue(.manual, lastCheck: now, now: now))
        #expect(schedule.isDue(.timer, lastCheck: now + 3_600, now: now))      // clock moved back

        let fast = Auto.Schedule.testing(interval: 60)
        #expect(fast.interval == 60 && fast.launchDelay == 30 && fast.tick == 15 && fast.launchGap == 60)
        #expect(fast.isDue(.timer, lastCheck: now - 61, now: now) && !fast.isDue(.launch, lastCheck: now - 30, now: now))
        #expect(Auto.Schedule.testing(interval: 1).interval == 10)
    }

    // MARK: Plan

    @Test func identicalManifestDoesNothing() {
        let plan = Self.plan(Self.manifest())
        #expect(plan.isEmpty && plan.blocked.isEmpty)
        #expect(Auto.decide(plan, conditions: .init()) == .upToDate)
    }

    @Test func newerInstalledPackIsAnUpdateNeverAnInstallOrRemoval() {
        // "en" is newer too, but not installed: the background never adds a language (or removes one).
        let plan = Self.plan(Self.manifest(ru: "v2", en: "v2"))
        #expect(plan.steps.map(\.id) == ["ru"])
        #expect(plan.steps.first?.kind == .update)
        #expect(plan.removals.isEmpty && plan.blocked.isEmpty)
        #expect(Auto.decide(plan, conditions: .init()) == .download(plan))

        // A pack present only as development links (no record) is left alone, even the required core.
        let devOnly = Self.plan(Self.manifest(core: "v2", ru: "v2"), installed: InstalledPacks(packs: ["ru": Self.entry("ru", "v1")]))
        #expect(devOnly.steps.map(\.id) == ["ru"])
    }

    @Test func addOnForThisMacIsAnUpdate() {
        var manifest = Self.manifest()
        manifest.packs[1] = InstallPlanTests.pack("ru", languages: ["ru"], addOns: ["h16g": "a2"])
        let installed = InstalledPacks(packs: ["core": Self.entry("core", "v1"), "ru": Self.entry("ru", "v1", addOn: "h16g", addOnVersion: "a1")])
        let plan = Self.plan(manifest, installed: installed, architecture: "h16g")
        #expect(plan.steps.map(\.kind) == [.addOn])
        #expect(Self.plan(manifest, installed: installed, architecture: "h14g").isEmpty)
    }

    @Test func updateNeedingNewerAppIsBlockedNotDownloaded() {
        let plan = Self.plan(Self.manifest(ru: "v2", ruMinApp: "9.0.0"))
        #expect(plan.steps.isEmpty)
        #expect(plan.blocked == ["ru": "9.0.0"])
        #expect(Auto.decide(plan, conditions: .init()) == .upToDate)
        // The installed version itself listing a newer minimum is no update to wait for.
        #expect(Self.plan(Self.manifest(ruMinApp: "9.0.0")).blocked.isEmpty)
        // Not installed: not reported.
        let enOnly = InstalledPacks(packs: ["core": Self.entry("core", "v1")])
        #expect(Self.plan(Self.manifest(ru: "v2", ruMinApp: "9.0.0"), installed: enOnly).blocked.isEmpty)
    }

    @Test func runtimeVariantDecidesTheVersion() {
        func variant(_ version: String, minApp: String? = nil) -> PackManifest.Variant {
            .init(version: version, installedBytes: 90, files: [.init(path: "ru.mlmodelc", size: 90)],
                  archive: .init(size: 95, parts: []), minAppVersion: minApp)
        }
        var manifest = Self.manifest()
        manifest.packs[1].runtimes = ["coreml": variant("c2")]
        let coreML = InstalledPacks(packs: ["core": Self.entry("core", "v1"), "ru": Self.entry("ru", "c1")])
        // Core ML (macOS 26): the variant's newer version is downloaded, as the variant.
        let plan = Self.plan(manifest, installed: coreML, runtime: "coreml")
        #expect(plan.steps.map(\.id) == ["ru"] && plan.steps.first?.pack.version == "c2")
        #expect(plan.steps.first?.pack.archive.size == 95)
        // Core AI (27): the base files are current.
        #expect(Self.plan(manifest, runtime: nil).isEmpty)
        // A variant that needs a newer app is blocked only on Core ML.
        manifest.packs[1].runtimes = ["coreml": variant("c2", minApp: "9.0.0")]
        #expect(Self.plan(manifest, installed: coreML, runtime: "coreml").blocked == ["ru": "9.0.0"])
        #expect(Self.plan(manifest, installed: coreML, runtime: "coreml").steps.isEmpty)
        #expect(Self.plan(manifest, runtime: nil).blocked.isEmpty)
    }

    // MARK: Conditions

    @Test func downloadsOnlyBetweenSessionsOnAPlainNetworkWithRoom() {
        let plan = Self.plan(Self.manifest(ru: "v2"))
        func decide(_ conditions: Auto.Conditions) -> Auto.Decision { Auto.decide(plan, conditions: conditions) }
        #expect(decide(.init(setupComplete: false)) == .deferred(.setup))
        #expect(decide(.init(deliveryBusy: true)) == .deferred(.busy))
        #expect(decide(.init(dictationActive: true)) == .deferred(.session))
        #expect(decide(.init(callActive: true)) == .deferred(.session))
        #expect(decide(.init(lowPowerMode: true)) == .deferred(.lowPower))
        #expect(decide(.init(restrictedNetwork: true)) == .deferred(.restrictedNetwork))
        #expect(decide(.init(freeBytes: plan.requiredFreeBytes - 1)) == .deferred(.lowDisk))
        #expect(decide(.init(freeBytes: plan.requiredFreeBytes)) == .download(plan))
        #expect(decide(.init(freeBytes: nil)) == .download(plan))

        #expect(Auto.canCheck(.init()) && Auto.canCheck(.init(lowPowerMode: true, restrictedNetwork: true)))
        #expect(!Auto.canCheck(.init(setupComplete: false)) && !Auto.canCheck(.init(deliveryBusy: true)))
    }

    @Test func callsAndLowPowerPauseADownloadDictationOnlyHoldsTheSwap() {
        #expect(Auto.shouldPause(.init()) == nil)
        #expect(Auto.shouldPause(.init(dictationActive: true)) == nil)
        #expect(Auto.shouldPause(.init(callActive: true)) == .session)
        #expect(Auto.shouldPause(.init(lowPowerMode: true)) == .lowPower)
        #expect(Auto.canSwap(.init(lowPowerMode: true, restrictedNetwork: true)))
        #expect(!Auto.canSwap(.init(dictationActive: true)) && !Auto.canSwap(.init(callActive: true)))
    }

    // MARK: Downloader

    /// An update downloads and extracts, then waits at the swap until `canSwap` allows it; the old files stay in
    /// place meanwhile. A fresh install does not ask.
    @Test func updateWaitsForTheSwapGate() async throws {
        var fixture = try Fixture("gate")
        defer { fixture.cleanup() }
        let file = "asr/asr.aimodel/weights.bin"
        try fixture.addPack("core", required: true, files: ["vad.bin": bytes(500, seed: 1)])
        try fixture.addPack("ru", languages: ["ru"], files: [file: bytes(3000, seed: 1)])
        try fixture.publishManifest()
        let downloader = fixture.downloader(appVersion: "0.2.1")
        let asked = Mutex(0)
        try await downloader.apply(await downloader.plan(try await downloader.fetchManifest(), wanted: ["ru"]),
                                   canSwap: { asked.withLock { $0 += 1 }; return true })
        #expect(asked.withLock { $0 } == 0)

        try fixture.addPack("ru", languages: ["ru"], version: "v2", files: [file: bytes(3000, seed: 2)])
        try fixture.publishManifest()
        let manifest = try await downloader.fetchManifest()
        let plan = Auto.plan(manifest: manifest, installed: await downloader.installedPacks(), architecture: nil,
                             appVersion: "0.2.1", runtime: nil)
        #expect(plan.steps.map(\.id) == ["ru"] && plan.steps.first?.kind == .update)
        let models = fixture.models
        let oldWhileWaiting = Mutex<[Bool]>([])
        try await downloader.apply(plan, canSwap: {
            let current = (try? Data(contentsOf: models.appending(path: "ru/\(file)"))) == bytes(3000, seed: 1)
            return oldWhileWaiting.withLock { seen in
                seen.append(current)
                return seen.count >= 3   // a session ends on the third look
            }
        })
        #expect(oldWhileWaiting.withLock { $0 } == [true, true, true])
        #expect(try Data(contentsOf: models.appending(path: "ru/\(file)")) == bytes(3000, seed: 2))
        #expect(InstalledPacks.load(from: models).packs["ru"]?.version == "v2")
        #expect(((try? FileManager.default.contentsOfDirectory(atPath: models.appending(path: ".staging").path)) ?? []).isEmpty)
    }

    /// Pausing while the swap waits keeps the old files and the downloaded archive (the next run resumes).
    @Test func pauseDuringTheSwapWaitKeepsTheOldFiles() async throws {
        var fixture = try Fixture("gatepause")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, files: ["a.bin": bytes(800, seed: 1)])
        try fixture.publishManifest()
        let downloader = fixture.downloader()
        try await downloader.apply(await downloader.plan(try await downloader.fetchManifest(), wanted: []))
        try fixture.addPack("core", required: true, version: "v2", files: ["a.bin": bytes(800, seed: 2)])
        try fixture.publishManifest()
        let plan = await downloader.plan(try await downloader.fetchManifest(), wanted: [])
        await #expect(throws: DeliveryError.paused) {
            try await downloader.apply(plan, canSwap: {
                await downloader.pause()
                return false
            })
        }
        #expect(try Data(contentsOf: fixture.models.appending(path: "core/a.bin")) == bytes(800, seed: 1))
        #expect(FileManager.default.fileExists(atPath: fixture.models.appending(path: ".downloads/core-v2.aea").path))
        try await downloader.apply(plan, canSwap: { true })
        #expect(try Data(contentsOf: fixture.models.appending(path: "core/a.bin")) == bytes(800, seed: 2))
    }

    @Test func refusedExpensiveOrConstrainedNetworkIsNotRetried() async throws {
        for reason in [URLError.NetworkUnavailableReason.expensive, .constrained] {
            let error = URLError(.notConnectedToInternet, userInfo: [NSURLErrorNetworkUnavailableReasonKey: reason.rawValue])
            let mapped = NestSession.map(error)
            #expect(mapped as? DeliveryError == .restrictedNetwork)
            #expect(!NestSession.isRetryable(mapped))
        }
        #expect(NestSession.map(URLError(.notConnectedToInternet)) as? DeliveryError == .offline)

        let fixture = try Fixture("restricted")
        defer { fixture.cleanup() }
        var configuration = await fixture.downloader().configuration
        configuration.allowsExpensiveNetwork = false
        configuration.allowsConstrainedNetwork = false
        let background = await ModelDownloader(configuration: configuration).session.configuration
        #expect(!background.allowsExpensiveNetworkAccess && !background.allowsConstrainedNetworkAccess)
        let foreground = await fixture.downloader().session.configuration
        #expect(foreground.allowsExpensiveNetworkAccess && foreground.allowsConstrainedNetworkAccess)
    }
}
