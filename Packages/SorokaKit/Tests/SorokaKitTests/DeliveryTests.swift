import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import SorokaDelivery

// MARK: - Mock host

/// In-memory model host behind URLProtocol: objects per host name (each test uses its own host), Range support,
/// HMAC check like the Worker, and scripted failures (cut a body after N bytes, ignore Range).
struct MockHost: Sendable {
    var objects: [String: Data] = [:]
    var hmacKey = Data(repeating: 7, count: 32)
    /// Path → bytes after which the next response for it fails (one-shot).
    var cutAfter: [String: Int] = [:]
    var ignoreRange = false
    var requests: [URLRequest] = []
}

let mockHosts = Mutex<[String: MockHost]>([:])

final class MockNestProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { request.url?.host()?.hasSuffix(".test") == true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let request = self.request
        guard let url = request.url, let host = url.host() else { return }
        let path = url.path()
        let key = String(path.dropFirst())
        let (state, cut) = mockHosts.withLock { hosts -> (MockHost?, Int?) in
            hosts[host]?.requests.append(request)
            let cut = hosts[host]?.cutAfter.removeValue(forKey: key)
            return (hosts[host], cut)
        }
        guard let state else { return fail(URLError(.cannotFindHost)) }
        let time = request.value(forHTTPHeaderField: "X-Soroka-Time").flatMap(Int.init) ?? 0
        let expected = NestSigner.signature(key: SymmetricKey(data: state.hmacKey), method: request.httpMethod ?? "GET",
                                            path: path, time: time)
        guard request.value(forHTTPHeaderField: "User-Agent")?.hasPrefix("Soroka/") == true,
              abs(Int(Date().timeIntervalSince1970) - time) <= 300,
              request.value(forHTTPHeaderField: "X-Soroka-Auth") == expected,
              let object = state.objects[key] else { return respond(404, [:], Data()) }
        var start = 0
        if !state.ignoreRange, let range = request.value(forHTTPHeaderField: "Range"),
           range.hasPrefix("bytes="), let offset = Int(range.dropFirst(6).split(separator: "-").first ?? "") {
            start = offset
        }
        let body = object.subdata(in: start..<object.count)
        let headers = start > 0 ? ["Content-Range": "bytes \(start)-\(object.count - 1)/\(object.count)"] : [:]
        guard let response = HTTPURLResponse(url: url, statusCode: start > 0 ? 206 : 200, httpVersion: "HTTP/1.1",
                                             headerFields: headers.merging(["Content-Length": "\(body.count)"]) { $1 }) else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        if let cut, cut < body.count {
            client?.urlProtocol(self, didLoad: body.prefix(cut))
            // Let the delivered bytes reach the task delegate before the connection "drops".
            DispatchQueue.global().asyncAfter(deadline: .now() + 0.2) { self.fail(URLError(.networkConnectionLost)) }
            return
        }
        // Several chunks, like a real body.
        var offset = 0
        while offset < body.count {
            let end = min(body.count, offset + 4096)
            client?.urlProtocol(self, didLoad: body.subdata(in: offset..<end))
            offset = end
        }
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}

    private func respond(_ status: Int, _ headers: [String: String], _ body: Data) {
        guard let url = request.url, let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1",
                                                                    headerFields: headers) else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    private func fail(_ error: URLError) { client?.urlProtocol(self, didFailWithError: error) }
}

// MARK: - Fixtures

struct Fixture {
    let host: String
    let root: URL
    let models: URL
    let packKey = SymmetricKey(size: .bits256)
    let signing = Curve25519.Signing.PrivateKey()
    var manifest = PackManifest(created: "2026-10-06T00:00:00Z", packs: [])

    init(_ name: String) throws {
        host = "\(name)-\(UUID().uuidString.prefix(8).lowercased()).test"
        root = FileManager.default.temporaryDirectory.appending(path: "soroka-delivery-\(UUID().uuidString)")
        models = root.appending(path: "models")
        try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        mockHosts.withLock { $0[host] = MockHost() }
    }

    func cleanup() {
        try? FileManager.default.removeItem(at: root)
        _ = mockHosts.withLock { $0.removeValue(forKey: host) }
    }

    var keyData: Data { packKey.withUnsafeBytes { Data($0) } }

    /// Builds a pack from `files` (relative path → content; a path inside `x.mlmodelc/` makes a bundle directory),
    /// uploads its parts to the mock host and adds it to the manifest as the pack's `coreml` variant (with a legacy base
    /// that only older apps would install).
    mutating func addPack(_ id: String, languages: [String] = [], required: Bool = false, version: String = "v1",
                          files: [String: Data], partSize: Int64 = 1000, minAppVersion: String = "0.1.0") throws {
        let source = root.appending(path: "src-\(id)-\(version)")
        for (path, data) in files {
            let url = source.appending(path: path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        let archive = root.appending(path: "\(id)-\(version).aea")
        try PackArchive.create(from: source, to: archive, key: packKey)
        let parts = try PackArchive.split(archive, into: root.appending(path: "parts-\(id)-\(version)"), prefix: "\(id).aea",
                                          partSize: partSize)
        var manifestParts: [PackManifest.Part] = []
        for part in parts {
            let path = "packs/\(version)/\(part.url.lastPathComponent)"
            let data = try Data(contentsOf: part.url)
            mockHosts.withLock { $0[host]?.objects[path] = data }
            manifestParts.append(PackManifest.Part(path: path, size: part.size, sha256: part.sha256))
        }
        let tops = Set(files.keys.map { path -> String in
            let c = path.split(separator: "/")
            if let i = c.firstIndex(where: { $0.hasSuffix(".mlmodelc") }) { return c[...i].joined(separator: "/") }
            return path
        })
        let entries = tops.sorted().map { PackManifest.File(path: $0, size: PackArchive.size(of: source.appending(path: $0))) }
        manifest.packs.removeAll { $0.id == id }
        let variant = PackManifest.Variant(version: version, installedBytes: entries.map(\.size).reduce(0, +), files: entries,
                                           archive: PackManifest.Archive(size: parts.map(\.size).reduce(0, +), parts: manifestParts),
                                           minAppVersion: minAppVersion)
        manifest.packs.append(PackManifest.Pack(
            id: id, title: id, languages: languages, required: required, version: "legacy-\(version)", minAppVersion: "0.1.0",
            installedBytes: 1, files: [.init(path: "legacy/\(id).aimodel", size: 1)],
            archive: PackManifest.Archive(size: 1, parts: [.init(path: "packs/legacy/\(id).aea.000", size: 1, sha256: "")]),
            runtimes: [PackManifest.runtime: variant]))
    }

    func publishManifest() throws {
        let data = try JSONEncoder().encode(manifest)
        let signature = try ManifestSignature.sign(manifest: data, privateKey: signing)
        mockHosts.withLock {
            $0[host]?.objects["manifest/latest.json"] = data
            $0[host]?.objects["manifest/latest.json.sig"] = signature
        }
    }

    func downloader(appVersion: String = "0.2.0") -> ModelDownloader {
        var configuration = ModelDownloader.Configuration(
            baseURL: URL(string: "https://\(host)")!, hmacKey: Data(repeating: 7, count: 32), packKey: keyData,
            manifestPublicKey: signing.publicKey.rawRepresentation, appVersion: appVersion, modelsDirectory: models)
        configuration.protocols = TestProtocols([MockNestProtocol.self])
        configuration.retryBaseDelay = 0.01
        configuration.maxRetries = 3
        return ModelDownloader(configuration: configuration)
    }

    var requests: [URLRequest] { mockHosts.withLock { $0[host]?.requests ?? [] } }
}

func bytes(_ count: Int, seed: UInt8) -> Data { Data((0..<count).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ Int(seed)) }) }

// MARK: - Tests

@Suite struct ManifestTests {
    func signed() throws -> (Data, Data, Curve25519.Signing.PrivateKey) {
        let key = Curve25519.Signing.PrivateKey()
        let manifest = PackManifest(created: "now", packs: [
            PackManifest.Pack(id: "core", title: "Основа", required: true, version: "a", installedBytes: 1,
                              files: [.init(path: "x", size: 1)], archive: .init(size: 1, parts: [.init(path: "p", size: 1, sha256: "00")])),
        ])
        let data = try JSONEncoder().encode(manifest)
        return (data, try ManifestSignature.sign(manifest: data, privateKey: key), key)
    }

    @Test func validSignatureDecodes() throws {
        let (data, signature, key) = try signed()
        let manifest = try ManifestSignature.verify(manifest: data, signature: signature, publicKey: key.publicKey.rawRepresentation)
        #expect(manifest.packs.map(\.id) == ["core"])
    }

    /// Localized pack titles: optional `titles`/`details` maps, older manifests (without them) still decode and fall
    /// back to the Russian `title`/`detail`; signed manifests carry the maps through.
    @Test func localizedTitlesAreOptional() throws {
        let old = Data(#"""
        {"schema":1,"created":"now","packs":[{"id":"ru","title":"Русский","detail":"Диктовка","languages":["ru"],
         "required":false,"version":"a","minAppVersion":"0.1.0","installedBytes":1,"files":[],
         "archive":{"compression":"none","size":1,"parts":[]},"addOns":[]}]}
        """#.utf8)
        let legacy = try JSONDecoder().decode(PackManifest.self, from: old).packs[0]
        #expect(legacy.titles == nil)
        #expect(legacy.localizedTitle(languages: ["en"]) == "Русский")
        #expect(legacy.localizedDetail(languages: ["en"]) == "Диктовка")

        let key = Curve25519.Signing.PrivateKey()
        let manifest = PackManifest(created: "now", packs: [
            PackManifest.Pack(id: "ru", title: "Русский", detail: "Диктовка", titles: ["ru": "Русский", "en": "Russian"],
                              details: ["en": "Dictation"], languages: ["ru"], version: "a", installedBytes: 1, files: [],
                              archive: .init(size: 1, parts: [])),
        ])
        let data = try JSONEncoder().encode(manifest)
        let signature = try ManifestSignature.sign(manifest: data, privateKey: key)
        let pack = try ManifestSignature.verify(manifest: data, signature: signature, publicKey: key.publicKey.rawRepresentation).packs[0]
        #expect(pack.localizedTitle(languages: ["en-GB", "ru"]) == "Russian")
        #expect(pack.localizedTitle(languages: ["ru"]) == "Русский")
        #expect(pack.localizedDetail(languages: ["de", "en"]) == "Dictation")
        #expect(pack.localizedDetail(languages: ["de"]) == "Диктовка")

        // The bundled catalog has English for every pack, and the encoder omits absent maps.
        for spec in try PackCatalog.bundled().packs {
            #expect(spec.titles?["en"]?.isEmpty == false && spec.details?["en"]?.isEmpty == false)
            #expect(spec.localizedTitle(languages: ["ru"]) == spec.title)
        }
        let plain = try JSONEncoder().encode(PackSpec(id: "x", title: "x", files: []))
        #expect(!String(decoding: plain, as: UTF8.self).contains("titles"))
    }

    @Test func tamperedManifestIsRejected() throws {
        let (data, signature, key) = try signed()
        var tampered = data
        tampered[tampered.count / 2] ^= 1
        #expect(throws: DeliveryError.badSignature) {
            try ManifestSignature.verify(manifest: tampered, signature: signature, publicKey: key.publicKey.rawRepresentation)
        }
    }

    @Test func otherKeyIsRejected() throws {
        let (data, signature, _) = try signed()
        let other = Curve25519.Signing.PrivateKey().publicKey.rawRepresentation
        #expect(throws: DeliveryError.badSignature) {
            try ManifestSignature.verify(manifest: data, signature: signature, publicKey: other)
        }
        #expect(throws: DeliveryError.badSignature) {
            try ManifestSignature.verify(manifest: data, signature: Data("garbage".utf8), publicKey: other)
        }
    }

    @Test func appVersions() {
        #expect(AppVersion.isAtLeast("0.2.0", "0.1.0"))
        #expect(AppVersion.isAtLeast("0.2", "0.2.0"))
        #expect(AppVersion.isAtLeast("0.3.0-beta1", "0.3.0"))
        #expect(!AppVersion.isAtLeast("0.1.9", "0.2.0"))
        #expect(AppVersion.isAtLeast("1.0.0", "0.9.12"))
    }

    @Test func bundledCatalog() throws {
        let catalog = try PackCatalog.bundled()
        #expect(catalog.pack("core")?.required == true)
        #expect(catalog.packIDs(for: ["ru"]) == ["core", "ru"])
        #expect(catalog.packIDs(for: ["ru", "en"]) == ["core", "ru", "en"])
        #expect(catalog.languages == ["ru", "en"])
    }

    @Test func catalogGlobs() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "soroka-catalog-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for name in ["m_stream_pal6.mlmodelc", "m_step_fp16.mlmodelc", "m_offline_pal6_104602.mlmodelc"] {
            try FileManager.default.createDirectory(at: root.appending(path: "en/\(name)"), withIntermediateDirectories: true)
        }
        try Data().write(to: root.appending(path: "en/vocab.json"))
        let spec = PackSpec(id: "en", title: "en", files: ["en/m_*.mlmodelc", "en/vocab.json"],
                            exclude: ["*_[0-9][0-9][0-9][0-9][0-9][0-9].mlmodelc"])
        #expect(try spec.resolveFiles(in: root) == ["en/m_step_fp16.mlmodelc", "en/m_stream_pal6.mlmodelc", "en/vocab.json"])
        let missing = PackSpec(id: "x", title: "x", files: ["en/nothing_*.mlmodelc"])
        #expect(throws: DeliveryError.missingFile("en/nothing_*.mlmodelc")) { try missing.resolveFiles(in: root) }
    }

    @Test func layoutPrefersDevelopmentLinks() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "soroka-layout-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appending(path: "ru/gigaam"), withIntermediateDirectories: true)
        #expect(ModelLayout.resolve("gigaam", root: root, packIDs: ["core", "ru"])?.path == root.appending(path: "ru/gigaam").path)
        try FileManager.default.createDirectory(at: root.appending(path: "gigaam"), withIntermediateDirectories: true)
        #expect(ModelLayout.resolve("gigaam", root: root, packIDs: ["core", "ru"])?.path == root.appending(path: "gigaam").path)
        #expect(ModelLayout.resolve("missing", root: root, packIDs: ["core", "ru"]) == nil)
    }
}

@Suite struct InstallPlanTests {
    /// A manifest pack: its `coreml` variant (what this app installs) has `version`, one file and an archive of 110 bytes;
    /// the legacy base (Core AI, for apps up to 0.2.3) has another version and an `.aimodel`.
    static func pack(_ id: String, version: String = "v1", languages: [String] = [], required: Bool = false,
                     minApp: String = "0.1.0") -> PackManifest.Pack {
        let variant = PackManifest.Variant(
            version: version, installedBytes: 100, files: [.init(path: "\(id).mlmodelc", size: 100)],
            archive: .init(size: 110, parts: [.init(path: "packs/\(version)/\(id).coreml.aea.000", size: 110, sha256: "")]),
            minAppVersion: minApp)
        return PackManifest.Pack(id: id, title: id, languages: languages, required: required, version: "legacy-\(version)",
                                 minAppVersion: "0.1.0", installedBytes: 90, files: [.init(path: "\(id).aimodel", size: 90)],
                                 archive: .init(size: 95, parts: [.init(path: "packs/legacy/\(id).aea.000", size: 95, sha256: "")]),
                                 runtimes: [PackManifest.runtime: variant])
    }

    let manifest = PackManifest(created: "", packs: [
        pack("core", required: true),
        pack("ru", languages: ["ru"]),
        pack("en", version: "v2", languages: ["en"]),
        pack("future", languages: ["de"], minApp: "9.0.0"),
    ])

    @Test func freshInstallAddsRequiredPacksAsTheirCoreMLVariant() {
        let plan = InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), appVersion: "0.2.0")
        #expect(plan.steps.map(\.id) == ["core", "ru"])
        #expect(plan.steps.allSatisfy { $0.kind == .install && $0.pack.version == "v1" })
        #expect(plan.steps.flatMap { $0.pack.files.map(\.path) } == ["core.mlmodelc", "ru.mlmodelc"])
        #expect(plan.steps.allSatisfy { $0.pack.addOns.isEmpty && $0.pack.runtimes == nil })
        #expect(plan.downloadBytes == 220)
        #expect(plan.requiredFreeBytes == 200 + 110 + 100_000_000)
        #expect(plan.removals.isEmpty)
    }

    @Test func updatesAndRemovals() {
        let installed = InstalledPacks(packs: [
            "core": .init(id: "core", version: "v1", installedBytes: 100, files: []),
            "ru": .init(id: "ru", version: "v1", installedBytes: 150, files: []),
            "en": .init(id: "en", version: "v1", installedBytes: 100, files: []),
        ])
        let plan = InstallPlan.compute(manifest: manifest, wanted: ["en"], installed: installed, appVersion: "0.2.0")
        #expect(plan.steps.map(\.id) == ["en"])
        #expect(plan.steps.first?.kind == .update)
        #expect(plan.removals == ["ru"])
    }

    @Test func upToDateIsEmptyWhateverTheLegacyBase() {
        let installed = InstalledPacks(packs: [
            "core": .init(id: "core", version: "v1", installedBytes: 100, files: []),
            "ru": .init(id: "ru", version: "v1", installedBytes: 100, files: []),
        ])
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: installed, appVersion: "0.2.0").isEmpty)
        // A re-published legacy base changes nothing for this app.
        var newer = manifest
        newer.packs[1].version = "legacy-v9"
        #expect(InstallPlan.compute(manifest: newer, wanted: ["ru"], installed: installed, appVersion: "0.2.0").isEmpty)
    }

    @Test func packWithoutCoreMLVariantIsNotPlanned() {
        var manifest = manifest
        manifest.packs[1].runtimes = nil
        #expect(manifest.installable("ru") == nil)
        let plan = InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: InstalledPacks(), appVersion: "0.2.0")
        #expect(plan.steps.map(\.id) == ["core"] && plan.blocked.isEmpty)
        // Installed earlier: kept, not removed.
        let installed = InstalledPacks(packs: ["ru": .init(id: "ru", version: "v1", installedBytes: 1, files: [])])
        #expect(InstallPlan.compute(manifest: manifest, wanted: ["ru"], installed: installed, appVersion: "0.2.0").removals.isEmpty)
    }

    @Test func tooOldAppIsBlocked() {
        let plan = InstallPlan.compute(manifest: manifest, wanted: ["future"], installed: InstalledPacks(), appVersion: "0.2.0")
        #expect(plan.blocked == ["future": "9.0.0"])
        #expect(plan.steps.map(\.id) == ["core"])
    }
}

@Suite struct PackArchiveTests {
    @Test func roundTripThroughPartsAndRejectsWrongKey() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "soroka-aea-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(path: "src")
        let files = ["m/model.mlmodelc/main.mlir": bytes(5000, seed: 1), "m/model.mlmodelc/weights/0.bin": bytes(12_345, seed: 2),
                     "m/vocab.json": Data("{}".utf8)]
        for (path, data) in files {
            try FileManager.default.createDirectory(at: source.appending(path: path).deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            try data.write(to: source.appending(path: path))
        }
        let key = SymmetricKey(size: .bits256)
        let archive = root.appending(path: "p.aea")
        try PackArchive.create(from: source, to: archive, key: key)
        let parts = try PackArchive.split(archive, into: root.appending(path: "parts"), prefix: "p.aea", partSize: 4096)
        #expect(parts.count > 2)
        #expect(parts.map(\.size).reduce(0, +) == PackArchive.size(of: archive))
        #expect(parts.last?.url.lastPathComponent == String(format: "p.aea.%03d", parts.count - 1))
        // Re-join, as the downloader does.
        let joined = root.appending(path: "joined.aea")
        var data = Data()
        for part in parts { data.append(try Data(contentsOf: part.url)) }
        try data.write(to: joined)
        let out = root.appending(path: "out")
        try PackArchive.extract(joined, to: out, key: key)
        for (path, content) in files { #expect(try Data(contentsOf: out.appending(path: path)) == content) }

        #expect(throws: DeliveryError.self) {
            try PackArchive.extract(joined, to: root.appending(path: "bad"), key: SymmetricKey(size: .bits256))
        }
        // Truncated archive.
        try data.prefix(data.count - 100).write(to: joined)
        #expect(throws: DeliveryError.self) { try PackArchive.extract(joined, to: root.appending(path: "cut"), key: key) }
    }

    @Test func signerMatchesWorkerFormat() {
        let key = SymmetricKey(data: Data(hex: "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")!)
        let signature = NestSigner.signature(key: key, method: "GET", path: "/manifest/latest.json", time: 1_791_000_000)
        let expected = Data(HMAC<SHA256>.authenticationCode(for: Data("GET\n/manifest/latest.json\n1791000000".utf8), using: key)).hex
        #expect(signature == expected)
        #expect(signature.count == 64)
    }
}

@Suite struct DownloaderTests {
    @Test func installsVerifiesAndRemoves() async throws {
        var fixture = try Fixture("install")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, files: ["vad/vad.mlmodelc/main.mlir": bytes(3000, seed: 3)])
        try fixture.addPack("ru", languages: ["ru"], files: ["asr/asr.mlmodelc/weights.bin": bytes(9000, seed: 4),
                                                              "asr/vocab.json": Data("{\"a\":1}".utf8)])
        try fixture.publishManifest()
        let downloader = fixture.downloader()
        let manifest = try await downloader.fetchManifest()
        let plan = await downloader.plan(manifest, wanted: ["ru"])
        #expect(plan.steps.map(\.id) == ["core", "ru"])
        let events = Mutex<[DeliveryEvent]>([])
        try await downloader.apply(plan) { event in events.withLock { $0.append(event) } }

        let models = fixture.models
        #expect(try Data(contentsOf: models.appending(path: "ru/asr/asr.mlmodelc/weights.bin")) == bytes(9000, seed: 4))
        #expect(try Data(contentsOf: models.appending(path: "core/vad/vad.mlmodelc/main.mlir")) == bytes(3000, seed: 3))
        let record = InstalledPacks.load(from: models)
        #expect(record.packs["ru"]?.version == "v1")
        #expect(record.packs["ru"]?.files == ["asr/asr.mlmodelc", "asr/vocab.json"])
        #expect(ModelLayout.resolve("asr/vocab.json", root: models, packIDs: ["core", "ru"]) != nil)
        // Archives are deleted after extraction; staging is empty.
        #expect(((try? FileManager.default.contentsOfDirectory(atPath: models.appending(path: ".downloads").path)) ?? []).isEmpty)
        #expect(((try? FileManager.default.contentsOfDirectory(atPath: models.appending(path: ".staging").path)) ?? []).isEmpty)
        let installed = events.withLock { $0 }.compactMap { if case .installed(let id, _) = $0 { id } else { nil } }
        #expect(installed == ["core", "ru"])
        // Every request carried exactly the allowed headers.
        for request in fixture.requests {
            let headers = Set((request.allHTTPHeaderFields ?? [:]).keys.map { $0.lowercased() })
            #expect(headers.isSubset(of: ["user-agent", "x-soroka-time", "x-soroka-auth", "accept-encoding", "range"]))
        }

        // Up to date: nothing to do. Unchecking Russian removes it.
        #expect(await downloader.plan(manifest, wanted: ["ru"]).isEmpty)
        let removal = await downloader.plan(manifest, wanted: [])
        #expect(removal.removals == ["ru"] && removal.steps.isEmpty)
        try await downloader.apply(removal)
        #expect(!FileManager.default.fileExists(atPath: models.appending(path: "ru").path))
        #expect(InstalledPacks.load(from: models).packs.keys.sorted() == ["core"])
    }

    @Test func interruptedTransferResumesWithRange() async throws {
        var fixture = try Fixture("resume")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, files: ["big.bin": bytes(20_000, seed: 9)], partSize: 6000)
        try fixture.publishManifest()
        let parts = fixture.manifest.packs[0].installable!.archive.parts
        #expect(parts.count >= 3)
        // The second part's first response is cut after 1000 bytes.
        mockHosts.withLock { $0[fixture.host]?.cutAfter[parts[1].path] = 1000 }
        let downloader = fixture.downloader()
        let manifest = try await downloader.fetchManifest()
        let retries = Mutex(0)
        try await downloader.apply(await downloader.plan(manifest, wanted: [])) { event in
            if case .retrying = event { retries.withLock { $0 += 1 } }
        }
        #expect(retries.withLock { $0 } == 1)
        #expect(try Data(contentsOf: fixture.models.appending(path: "core/big.bin")) == bytes(20_000, seed: 9))
        let ranges = fixture.requests.filter { $0.url?.path() == "/" + parts[1].path }.map { $0.value(forHTTPHeaderField: "Range") }
        #expect(ranges == [nil, "bytes=1000-"])
    }

    @Test func partialFileOnDiskResumesAndIgnoredRangeRestartsPart() async throws {
        var fixture = try Fixture("partial")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, version: "v7", files: ["a.bin": bytes(8000, seed: 5)], partSize: 3000)
        try fixture.publishManifest()
        let pack = try #require(fixture.manifest.packs[0].installable)
        // Simulate a paused download: the first part and 500 bytes of the second are on disk.
        var archive = Data()
        for part in pack.archive.parts { archive.append(mockHosts.withLock { $0[fixture.host]!.objects[part.path]! }) }
        let downloads = fixture.models.appending(path: ".downloads")
        try FileManager.default.createDirectory(at: downloads, withIntermediateDirectories: true)
        try archive.prefix(3500).write(to: downloads.appending(path: "core-v7.aea"))
        try Data("stale".utf8).write(to: downloads.appending(path: "core-v6.aea"))

        let downloader = fixture.downloader()
        let manifest = try await downloader.fetchManifest()
        try await downloader.apply(await downloader.plan(manifest, wanted: []))
        #expect(try Data(contentsOf: fixture.models.appending(path: "core/a.bin")) == bytes(8000, seed: 5))
        let requested = fixture.requests.compactMap { $0.url?.path() }.filter { $0.hasPrefix("/packs/") }
        #expect(!requested.contains("/" + pack.archive.parts[0].path))   // already complete: verified, not fetched
        let second = fixture.requests.first { $0.url?.path() == "/" + pack.archive.parts[1].path }
        #expect(second?.value(forHTTPHeaderField: "Range") == "bytes=500-")
        #expect(!FileManager.default.fileExists(atPath: downloads.appending(path: "core-v6.aea").path))

        // A host that ignores Range: the part restarts from its first byte and still verifies.
        var again = try Fixture("norange")
        defer { again.cleanup() }
        try again.addPack("core", required: true, files: ["a.bin": bytes(8000, seed: 6)], partSize: 3000)
        try again.publishManifest()
        mockHosts.withLock { $0[again.host]?.ignoreRange = true; $0[again.host]?.cutAfter[again.manifest.packs[0].installable!.archive.parts[0].path] = 100 }
        let other = again.downloader()
        try await other.apply(await other.plan(try await other.fetchManifest(), wanted: []))
        #expect(try Data(contentsOf: again.models.appending(path: "core/a.bin")) == bytes(8000, seed: 6))
    }

    @Test func corruptPartFailsAfterRetries() async throws {
        var fixture = try Fixture("corrupt")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, files: ["a.bin": bytes(4000, seed: 1)], partSize: 100_000)
        try fixture.publishManifest()
        let path = fixture.manifest.packs[0].installable!.archive.parts[0].path
        mockHosts.withLock { $0[fixture.host]?.objects[path]?[10] ^= 0xFF }
        let downloader = fixture.downloader()
        let plan = await downloader.plan(try await downloader.fetchManifest(), wanted: [])
        await #expect(throws: DeliveryError.checksumMismatch(path)) { try await downloader.apply(plan) }
        #expect(!FileManager.default.fileExists(atPath: fixture.models.appending(path: "core").path))
    }

    @Test func refusedRequestsAndBadSignature() async throws {
        var fixture = try Fixture("refused")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, files: ["a.bin": bytes(10, seed: 1)])
        try fixture.publishManifest()
        mockHosts.withLock { $0[fixture.host]?.hmacKey = Data(repeating: 1, count: 32) }
        await #expect(throws: DeliveryError.notFound("manifest/latest.json")) { try await fixture.downloader().fetchManifest() }

        mockHosts.withLock {
            $0[fixture.host]?.hmacKey = Data(repeating: 7, count: 32)
            $0[fixture.host]?.objects["manifest/latest.json.sig"] = try! ManifestSignature.sign(
                manifest: Data("other".utf8), privateKey: Curve25519.Signing.PrivateKey())
        }
        await #expect(throws: DeliveryError.badSignature) { try await fixture.downloader().fetchManifest() }
    }

    @Test func insufficientSpaceStopsBeforeDownloading() async throws {
        var fixture = try Fixture("space")
        defer { fixture.cleanup() }
        try fixture.addPack("core", required: true, files: ["a.bin": bytes(1000, seed: 1)])
        try fixture.publishManifest()
        var configuration = await fixture.downloader().configuration
        configuration.availableSpace = { _ in 1000 }
        let downloader = ModelDownloader(configuration: configuration)
        let plan = await downloader.plan(try await downloader.fetchManifest(), wanted: [])
        await #expect(throws: DeliveryError.self) { try await downloader.apply(plan) }
        #expect(!fixture.requests.contains { $0.url?.path().hasPrefix("/packs/") == true })
    }

    @Test func olderSignedManifestIsRejected() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "manifest-seen-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let newer = PackManifest(created: "2026-10-06T12:00:00Z", packs: [])
        let older = PackManifest(created: "2026-10-01T12:00:00Z", packs: [])
        try ManifestFreshness.accept(newer, in: dir)
        #expect(throws: DeliveryError.self) { try ManifestFreshness.accept(older, in: dir) }
        try ManifestFreshness.accept(newer, in: dir) // same manifest again is fine
    }
}
