import CryptoKit
import Foundation
import SorokaDelivery

// soroka-pack: builds the downloadable model packs (Tools/pack_models.sh wraps it with the keychain and wrangler).
//
//   soroka-pack files   [--models DIR] [--catalog packs.json]
//   soroka-pack build   --models DIR --out DIR [--catalog F] [--prefix P] [--compression none|lzfse] [--part-mib 95]
//                       [--previous manifest.json] [--arch h16g,…] [--runtimes all|none|coreml,…] [--force]
//                       runtime variants (packs.json `runtimes`, e.g. the Core ML `.mlmodelc` files of macOS 26) are
//                       archived as their own version next to the base pack (default: every declared variant)
//                       env SOROKA_PACK_KEY (hex, 32 bytes), SOROKA_MANIFEST_SIGNING_KEY (base64 raw Ed25519)
//   soroka-pack keygen  pack|signing              new key on stdout (pipe it into `security add-generic-password`)
//   soroka-pack public-key                        public key of SOROKA_MANIFEST_SIGNING_KEY (base64, for project.yml)
//   soroka-pack verify  --manifest F [--sig F] --public-key B64
//   soroka-pack missing --base URL --manifest F [--local DIR]   parts not on the host yet (env SOROKA_NEST_HMAC)
//   soroka-pack get     --base URL --path P [--offset N]   one signed request (env SOROKA_NEST_HMAC)
//   soroka-pack install --base URL --models DIR --languages ru,en --public-key B64 [--manifest-path P] [--arch A]
//                       [--app-version V]     real download through ModelDownloader (env SOROKA_NEST_HMAC, SOROKA_PACK_KEY)
//   soroka-pack probe   --base URL [--path P] [--slices 2,4,8] [--repeats 3]   download throughput: one request vs N
//                       concurrent ranges of one part (read-only GETs; env SOROKA_NEST_HMAC)
//
// Secrets come only from the environment and are never printed (except by `keygen`, whose output is meant for a pipe).

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

let command = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "help"
let arguments = Array(CommandLine.arguments.dropFirst(2))

func option(_ name: String) -> String? {
    guard let i = arguments.firstIndex(of: "--\(name)"), i + 1 < arguments.count else { return nil }
    return arguments[i + 1]
}

func flag(_ name: String) -> Bool { arguments.contains("--\(name)") }

func required(_ name: String) throws -> String {
    guard let value = option(name) else { throw Failure("missing --\(name)") }
    return value
}

func env(_ name: String) throws -> String {
    guard let value = ProcessInfo.processInfo.environment[name], !value.isEmpty else { throw Failure("missing env \(name)") }
    return value.trimmingCharacters(in: .whitespacesAndNewlines)
}

func expand(_ path: String) -> URL {
    URL(filePath: (path as NSString).expandingTildeInPath).standardizedFileURL
}

func defaultModels() -> URL { URL.applicationSupportDirectory.appending(path: "Soroka/models") }

func catalog() throws -> PackCatalog {
    if let path = option("catalog") { return try PackCatalog(data: Data(contentsOf: expand(path))) }
    return try PackCatalog.bundled()
}

func human(_ bytes: Int64) -> String { ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }

func stderr(_ line: String) { FileHandle.standardError.write(Data((line + "\n").utf8)) }

func signingKey() throws -> Curve25519.Signing.PrivateKey {
    guard let raw = Data(base64Encoded: try env("SOROKA_MANIFEST_SIGNING_KEY")),
          let key = try? Curve25519.Signing.PrivateKey(rawRepresentation: raw) else {
        throw Failure("SOROKA_MANIFEST_SIGNING_KEY is not a base64 raw Ed25519 private key")
    }
    return key
}

func packKey() throws -> SymmetricKey {
    guard let raw = Data(hex: try env("SOROKA_PACK_KEY")), raw.count == 32 else {
        throw Failure("SOROKA_PACK_KEY must be 64 hex characters")
    }
    return SymmetricKey(data: raw)
}

// MARK: - Content

/// Hash of a file or directory tree: relative paths + file bytes, in sorted order (symlinks followed).
func contentHash(_ url: URL) throws -> String {
    var hasher = SHA256()
    func visit(_ url: URL, _ relative: String) throws {
        let real = url.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: real.path, isDirectory: &isDirectory) else {
            throw Failure("missing \(url.path)")
        }
        if isDirectory.boolValue {
            hasher.update(data: Data("d \(relative)\n".utf8))
            for name in try FileManager.default.contentsOfDirectory(atPath: real.path).sorted() where name != ".DS_Store" {
                try visit(real.appending(path: name), relative + "/" + name)
            }
        } else {
            hasher.update(data: Data("f \(relative)\n".utf8))
            let handle = try FileHandle(forReadingFrom: real)
            defer { try? handle.close() }
            while let data = try handle.read(upToCount: 8 << 20), !data.isEmpty { hasher.update(data: data) }
        }
    }
    try visit(url, url.lastPathComponent)
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

/// Copies `source` to `destination` dereferencing every symlink (APFS clones for files: no extra disk).
func materialize(_ source: URL, to destination: URL) throws {
    let real = source.resolvingSymlinksInPath()
    var isDirectory: ObjCBool = false
    guard FileManager.default.fileExists(atPath: real.path, isDirectory: &isDirectory) else { throw Failure("missing \(source.path)") }
    if isDirectory.boolValue {
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        for name in try FileManager.default.contentsOfDirectory(atPath: real.path) where name != ".DS_Store" {
            try materialize(real.appending(path: name), to: destination.appending(path: name))
        }
    } else {
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: real, to: destination)
    }
}

/// `<name>.<arch>.aimodelc` next to the pack's `.aimodel` files whose `sourceHash` matches the asset (a stale one is
/// skipped: the app would ignore it anyway), grouped by architecture.
func aotFiles(for files: [String], in models: URL) -> [String: [String]] {
    var out: [String: [String]] = [:]
    for file in files where file.hasSuffix(".aimodel") {
        let url = models.appending(path: file)
        let base = url.deletingPathExtension().lastPathComponent
        let directory = url.deletingLastPathComponent()
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.resolvingSymlinksInPath().path)) ?? []
        for name in names.sorted() where name.hasPrefix(base + ".") && name.hasSuffix(".aimodelc") {
            let arch = String(name.dropFirst(base.count + 1).dropLast(".aimodelc".count))
            guard !arch.isEmpty, !arch.contains(".") else { continue }
            let compiled = directory.appending(path: name)
            let built = (try? Data(contentsOf: compiled.appending(path: "metadata.json")))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }?["sourceHash"] as? String
            let source = (try? Data(contentsOf: url.appending(path: "main.hash")))?.map { String(format: "%02X", $0) }.joined()
            if let built, let source, built.uppercased() != source {
                stderr("skip stale \(name) (built from another \(base).aimodel)")
                continue
            }
            let relative = (file as NSString).deletingLastPathComponent
            out[arch, default: []].append(relative.isEmpty ? name : "\(relative)/\(name)")
        }
    }
    return out
}

// MARK: - Commands

/// Runtime variants to build: `--runtimes all` (default) | `none` | a comma list ("coreml").
func selectedRuntimes(_ spec: PackSpec) -> [String] {
    let declared = (spec.runtimes ?? [:]).keys.sorted()
    switch option("runtimes") ?? "all" {
    case "all": return declared
    case "none": return []
    case let list:
        let wanted = Set(list.split(separator: ",").map(String.init))
        return declared.filter(wanted.contains)
    }
}

func files() throws {
    let models = option("models").map(expand) ?? defaultModels()
    var totals: [String: Int64] = [:]
    for spec in try catalog().packs {
        for runtime in [nil] + selectedRuntimes(spec).map(Optional.some) {
            let list = try spec.forRuntime(runtime).resolveFiles(in: models)
            let sizes = list.map { PackArchive.size(of: models.appending(path: $0)) }
            let size = sizes.reduce(0, +)
            totals[runtime ?? "base", default: 0] += size
            print("\(spec.id)\(runtime.map { " [\($0)]" } ?? "")\t\(human(size))\t(\(spec.title))")
            for (file, bytes) in zip(list, sizes) { print("  \(human(bytes))\t\(file)") }
            guard runtime == nil else { continue }
            for (arch, extra) in aotFiles(for: list, in: models).sorted(by: { $0.key < $1.key }) {
                let bytes = extra.map { PackArchive.size(of: models.appending(path: $0)) }.reduce(0, +)
                print("  + AOT \(arch)\t\(human(bytes))\t\(extra.joined(separator: ", "))")
            }
        }
    }
    for (runtime, total) in totals.sorted(by: { $0.key < $1.key }) {
        print("total \(runtime)\t\(human(total))\(runtime == "base" ? " (without AOT)" : "")")
    }
}

/// Version of a file set: content hashes of every entry (+ the runtime, so a variant never shares a base version).
func filesVersion(of list: [String], in models: URL, runtime: String? = nil) throws -> String {
    let listing = (runtime.map { ["runtime \($0)"] } ?? []) + (try list.map { "\($0) \(try contentHash(models.appending(path: $0)))" })
    return String(SHA256.hash(data: Data(listing.joined(separator: "\n").utf8)).map { String(format: "%02x", $0) }.joined().prefix(16))
}

// swiftlint:disable:next function_parameter_count - one call site; a CLI step, every argument is a flag
func archive(_ entries: [String], from models: URL, name: String, version: String, prefix: String,
             out: URL, stage: URL, key: SymmetricKey, compression: PackArchive.Compression, partSize: Int64) throws
    -> (files: [PackManifest.File], archive: PackManifest.Archive) {
    let root = stage.appending(path: "\(name)-root")
    try? FileManager.default.removeItem(at: root)
    defer { try? FileManager.default.removeItem(at: root) }
    var files: [PackManifest.File] = []
    for entry in entries {
        try materialize(models.appending(path: entry), to: root.appending(path: entry))
        files.append(PackManifest.File(path: entry, size: PackArchive.size(of: root.appending(path: entry))))
    }
    let whole = stage.appending(path: "\(name).aea")
    defer { try? FileManager.default.removeItem(at: whole) }
    try PackArchive.create(from: root, to: whole, key: key, compression: compression)
    let directory = out.appending(path: "\(prefix)packs/\(version)")
    let parts = try PackArchive.split(whole, into: directory, prefix: "\(name).aea", partSize: partSize)
    let manifestParts = parts.map {
        PackManifest.Part(path: "\(prefix)packs/\(version)/\($0.url.lastPathComponent)", size: $0.size, sha256: $0.sha256)
    }
    return (files, PackManifest.Archive(compression: compression.rawValue, size: parts.map(\.size).reduce(0, +),
                                        parts: manifestParts))
}

func build() throws {
    let models = expand(try required("models"))
    let out = expand(try required("out"))
    let prefix = option("prefix").map { $0.hasSuffix("/") || $0.isEmpty ? $0 : $0 + "/" } ?? ""
    let compression = PackArchive.Compression(rawValue: option("compression") ?? "none") ?? .none
    let partSize = Int64(option("part-mib").flatMap(Int.init) ?? 95) << 20
    guard partSize <= 95 << 20 else { throw Failure("--part-mib must be ≤ 95 (Cloudflare API request body limit is 100 MB)") }
    let architectures = option("arch").map { Set($0.split(separator: ",").map(String.init)) }
    let key = try packKey()
    let signer = try signingKey()
    let manifestURL = out.appending(path: "\(prefix)manifest/latest.json")
    let previousURL = option("previous").map(expand) ?? manifestURL
    let previous = flag("force") ? nil : (try? Data(contentsOf: previousURL))
        .flatMap { try? JSONDecoder().decode(PackManifest.self, from: $0) }
    let stage = out.appending(path: ".stage")
    try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: stage) }

    var packs: [PackManifest.Pack] = []
    for spec in try catalog().packs {
        let list = try spec.resolveFiles(in: models)
        stderr("\(spec.id): hashing \(list.count) entries…")
        let version = try filesVersion(of: list, in: models)
        var aot = aotFiles(for: list, in: models)
        // AOT add-ons are opt-in (deferred: on-device specialization + the CPU bridge cover the first launch, and
        // per-architecture add-ons multiply download and R2 size). `--arch all` or `--arch h16g,…` to include them.
        if let architectures, !architectures.contains("all") { aot = aot.filter { architectures.contains($0.key) } } else if architectures == nil { aot = [:] }

        let old = previous?.pack(spec.id)
        let base: (files: [PackManifest.File], archive: PackManifest.Archive)
        if let old, old.version == version {
            stderr("\(spec.id): unchanged (\(version)), reusing")
            base = (old.files, old.archive)
        } else {
            stderr("\(spec.id): archiving \(version)…")
            base = try archive(list, from: models, name: spec.id, version: version, prefix: prefix, out: out,
                               stage: stage, key: key, compression: compression, partSize: partSize)
        }
        var addOns: [PackManifest.AddOn] = []
        for (arch, extra) in aot.sorted(by: { $0.key < $1.key }) {
            let listing = try extra.map { "\($0) \(try contentHash(models.appending(path: $0)))" }.joined(separator: "\n")
            let addOnVersion = String(SHA256.hash(data: Data(listing.utf8)).map { String(format: "%02x", $0) }.joined().prefix(16))
            if let reused = old?.addOn(for: arch), old?.version == version, reused.version == addOnVersion {
                addOns.append(reused)
                continue
            }
            stderr("\(spec.id): archiving AOT \(arch) \(addOnVersion)…")
            let built = try archive(extra, from: models, name: "\(spec.id).\(arch).\(addOnVersion.prefix(8))",
                                    version: version, prefix: prefix, out: out, stage: stage, key: key,
                                    compression: compression, partSize: partSize)
            addOns.append(PackManifest.AddOn(architecture: arch, version: addOnVersion,
                                             installedBytes: built.files.map(\.size).reduce(0, +), files: built.files,
                                             archive: built.archive))
        }
        var variants: [String: PackManifest.Variant] = [:]
        for runtime in selectedRuntimes(spec) {
            let variantSpec = spec.forRuntime(runtime)
            let entries = try variantSpec.resolveFiles(in: models)
            let variantVersion = try filesVersion(of: entries, in: models, runtime: runtime)
            let minimum = spec.runtimes?[runtime]?.minAppVersion
            if var reused = old?.runtimes?[runtime], reused.version == variantVersion {
                stderr("\(spec.id) [\(runtime)]: unchanged (\(variantVersion)), reusing")
                reused.minAppVersion = minimum
                variants[runtime] = reused
                continue
            }
            stderr("\(spec.id) [\(runtime)]: archiving \(variantVersion)…")
            let built = try archive(entries, from: models, name: "\(spec.id).\(runtime)", version: variantVersion,
                                    prefix: prefix, out: out, stage: stage, key: key, compression: compression,
                                    partSize: partSize)
            variants[runtime] = PackManifest.Variant(version: variantVersion, installedBytes: built.files.map(\.size).reduce(0, +),
                                                     files: built.files, archive: built.archive, minAppVersion: minimum)
        }
        packs.append(PackManifest.Pack(
            id: spec.id, title: spec.title, detail: spec.detail, titles: spec.titles, details: spec.details,
            languages: spec.languages, required: spec.required,
            version: version, minAppVersion: spec.minAppVersion, installedBytes: base.files.map(\.size).reduce(0, +),
            files: base.files, archive: base.archive, addOns: addOns, runtimes: variants.isEmpty ? nil : variants))
    }
    let manifest = PackManifest(created: ISO8601DateFormatter().string(from: Date()), packs: packs)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let data = try encoder.encode(manifest)
    try FileManager.default.createDirectory(at: manifestURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: manifestURL, options: .atomic)
    try ManifestSignature.sign(manifest: data, privateKey: signer)
        .write(to: manifestURL.appendingPathExtension("sig"), options: .atomic)
    for pack in packs {
        let aot = pack.addOns.map { "\($0.architecture) \(human($0.archive.size))" }.joined(separator: ", ")
        print("\(pack.id)\t\(pack.version)\tdownload \(human(pack.archive.size)) (\(pack.archive.parts.count) part(s)), installed \(human(pack.installedBytes))\(aot.isEmpty ? "" : "\tAOT: \(aot)")")
        for (runtime, variant) in (pack.runtimes ?? [:]).sorted(by: { $0.key < $1.key }) {
            print("  [\(runtime)]\t\(variant.version)\tdownload \(human(variant.archive.size)) "
                  + "(\(variant.archive.parts.count) part(s)), installed \(human(variant.installedBytes)), "
                  + "app ≥ \(variant.minAppVersion ?? pack.minAppVersion)")
        }
    }
    print("manifest: \(manifestURL.path)")
}

func keygen() throws {
    switch arguments.first {
    case "pack":
        print(SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }.hex)
    case "signing":
        print(Curve25519.Signing.PrivateKey().rawRepresentation.base64EncodedString())
    default:
        throw Failure("usage: soroka-pack keygen pack|signing")
    }
}

func verify() throws {
    let manifestURL = expand(try required("manifest"))
    let signatureURL = option("sig").map(expand) ?? manifestURL.appendingPathExtension("sig")
    guard let publicKey = Data(base64Encoded: try required("public-key")) else { throw Failure("bad --public-key") }
    let manifest = try ManifestSignature.verify(manifest: Data(contentsOf: manifestURL), signature: Data(contentsOf: signatureURL),
                                                publicKey: publicKey)
    let variants = manifest.packs.flatMap { pack in (pack.runtimes ?? [:]).keys.sorted().map { "\(pack.id) [\($0)]" } }
    let extra = variants.isEmpty ? "" : " + variants \(variants.joined(separator: ", "))"
    print("OK: signature valid, \(manifest.packs.count) pack(s)\(extra), created \(manifest.created)")
}

func missing() async throws {
    guard let base = URL(string: try required("base")) else { throw Failure("bad --base") }
    guard let hmac = Data(hex: try env("SOROKA_NEST_HMAC")) else { throw Failure("SOROKA_NEST_HMAC must be hex") }
    let manifest = try JSONDecoder().decode(PackManifest.self, from: Data(contentsOf: expand(try required("manifest"))))
    let signer = NestSigner(baseURL: base, hmacKey: hmac, appVersion: "0-pack")
    let session = URLSession(configuration: .ephemeral)
    let parts = manifest.packs.flatMap { [$0.archive] + $0.addOns.map(\.archive) + ($0.runtimes ?? [:]).values.map(\.archive) }
        .flatMap(\.parts)
    for part in parts {
        let (_, response) = try await session.data(for: signer.request(part.path, method: "HEAD"))
        let http = response as? HTTPURLResponse
        if http?.statusCode != 200 || http?.expectedContentLength != part.size { print(part.path) }
    }
}

/// One signed GET (optionally from `--offset`): prints status, Content-Range and body length — checks the Worker.
func get() async throws {
    guard let base = URL(string: try required("base")) else { throw Failure("bad --base") }
    guard let hmac = Data(hex: try env("SOROKA_NEST_HMAC")) else { throw Failure("SOROKA_NEST_HMAC must be hex") }
    let signer = NestSigner(baseURL: base, hmacKey: hmac, appVersion: "0-pack")
    let request = try signer.request(try required("path"), offset: Int64(option("offset") ?? "0") ?? 0)
    let (data, response) = try await URLSession(configuration: .ephemeral).data(for: request)
    let http = response as? HTTPURLResponse
    print("status \(http?.statusCode ?? 0) content-range \(http?.value(forHTTPHeaderField: "Content-Range") ?? "-") bytes \(data.count) sha256 \(Data(SHA256.hash(data: data)).hex)")
}

func install() async throws {
    guard let base = URL(string: try required("base")) else { throw Failure("bad --base") }
    guard let hmac = Data(hex: try env("SOROKA_NEST_HMAC")) else { throw Failure("SOROKA_NEST_HMAC must be hex") }
    guard let pack = Data(hex: try env("SOROKA_PACK_KEY")) else { throw Failure("SOROKA_PACK_KEY must be hex") }
    guard let publicKey = Data(base64Encoded: try required("public-key")) else { throw Failure("bad --public-key") }
    var configuration = ModelDownloader.Configuration(
        baseURL: base, hmacKey: hmac, packKey: pack, manifestPublicKey: publicKey,
        appVersion: option("app-version") ?? "9.9.9", modelsDirectory: expand(try required("models")),
        architecture: option("arch"))
    if let path = option("manifest-path") { configuration.manifestPath = path }
    let languages = Set((option("languages") ?? "ru").split(separator: ",").map(String.init))
    let downloader = ModelDownloader(configuration: configuration)
    let manifest = try await downloader.fetchManifest()
    print("manifest OK: \(manifest.packs.map { "\($0.id) \($0.version)" }.joined(separator: ", "))")
    let wanted = Set(manifest.packs.filter { $0.required || !languages.isDisjoint(with: $0.languages) }.map(\.id))
    let plan = await downloader.plan(manifest, wanted: wanted)
    print("plan: \(plan.steps.map { "\($0.kind.rawValue) \($0.id)" }.joined(separator: ", ")); remove: \(plan.removals); download \(human(plan.downloadBytes))")
    let started = Date()
    try await downloader.apply(plan) { event in
        switch event {
        case .progress(let p) where p.receivedBytes == p.totalBytes: print("  \(p.packID): \(human(p.receivedBytes)) received")
        case .progress: break
        case .retrying(let pack, let attempt, let delay, let reason): print("  \(pack): retry \(attempt) in \(delay) s (\(reason))")
        case .started(let pack, let total): print("  \(pack): downloading \(human(total))")
        case .extracting(let pack): print("  \(pack): extracting")
        case .installed(let pack, let version): print("  \(pack): installed \(version)")
        case .removed(let pack): print("  \(pack): removed")
        }
    }
    print(String(format: "done in %.1f s", Date().timeIntervalSince(started)))
}

/// Collects a task's protocol (`h3`, `h2`, `http/1.1`) from its metrics.
final class ProtocolProbe: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var names: [String] = []
    var protocols: [String] { lock.withLock { names } }

    func urlSession(_ session: URLSession, task: URLSessionTask, didFinishCollecting metrics: URLSessionTaskMetrics) {
        let name = metrics.transactionMetrics.last?.networkProtocolName ?? "?"
        lock.withLock { names.append(name) }
    }
}

/// Read-only throughput probe of the model host: downloads one real archive part (the largest in the manifest, or
/// `--path`) as one request, then as N concurrent Range requests of equal slices, in one URLSession and in a
/// URLSession per slice; `--repeats` rounds, configurations interleaved within a round. Prints MB/s and protocol.
///   soroka-pack probe --base URL [--path P] [--slices 2,4,8] [--repeats 3]      env SOROKA_NEST_HMAC
func probe() async throws {
    guard let base = URL(string: try required("base")) else { throw Failure("bad --base") }
    guard let hmac = Data(hex: try env("SOROKA_NEST_HMAC")) else { throw Failure("SOROKA_NEST_HMAC must be hex") }
    let signer = NestSigner(baseURL: base, hmacKey: hmac, appVersion: "0-pack")
    func makeSession(_ delegate: ProtocolProbe) -> URLSession {
        // Same configuration as the app's NestSession: ephemeral, no cache or cookies.
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.timeoutIntervalForRequest = 60
        return URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    }
    let path: String, size: Int64
    if let given = option("path") {
        let probeDelegate = ProtocolProbe()
        let (_, response) = try await makeSession(probeDelegate).data(for: signer.request(given, method: "HEAD"))
        path = given
        size = (response as? HTTPURLResponse)?.expectedContentLength ?? 0
    } else {
        let (data, _) = try await makeSession(ProtocolProbe()).data(for: signer.request("manifest/latest.json"))
        let manifest = try JSONDecoder().decode(PackManifest.self, from: data)
        let parts = manifest.packs.flatMap { [$0.archive] + $0.addOns.map(\.archive) }.flatMap(\.parts)
        guard let largest = parts.max(by: { $0.size < $1.size }) else { throw Failure("no parts in the manifest") }
        path = largest.path
        size = largest.size
    }
    guard size > 0 else { throw Failure("unknown size of \(path)") }
    let slices = (option("slices") ?? "2,4,8").split(separator: ",").compactMap { Int($0) }
    let repeats = Int(option("repeats") ?? "3") ?? 3
    print("part \(path): \(human(size)); slices \(slices), \(repeats) repeats")

    struct Config { var slices: Int; var separateSessions: Bool
        var name: String { slices == 1 ? "1 request" : "\(slices) ranges, \(separateSessions ? "\(slices) sessions" : "1 session")" }
    }
    let configs = [Config(slices: 1, separateSessions: false)]
        + slices.flatMap { [Config(slices: $0, separateSessions: false), Config(slices: $0, separateSessions: true)] }
    var results: [String: [Double]] = [:]
    var protocols: [String: Set<String>] = [:]
    var total: Int64 = 0
    for round in 0..<repeats {
        // Rotate the order each round so a drift in the network does not favor one configuration.
        let order = configs.indices.map { configs[($0 + round) % configs.count] }
        for config in order {
            let delegate = ProtocolProbe()
            let shared = makeSession(delegate)
            let bounds = (0..<config.slices).map { i in
                (size * Int64(i) / Int64(config.slices), size * Int64(i + 1) / Int64(config.slices) - 1)
            }
            let started = Date()
            let received = try await withThrowingTaskGroup(of: Int.self) { group in
                for (from, to) in bounds {
                    let session = config.separateSessions ? makeSession(delegate) : shared
                    var request = try signer.request(path)
                    if config.slices > 1 { request.setValue("bytes=\(from)-\(to)", forHTTPHeaderField: "Range") }
                    group.addTask {
                        let (data, response) = try await session.data(for: request)
                        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                        guard status == (config.slices > 1 ? 206 : 200), Int64(data.count) == to - from + 1 else {
                            throw Failure("HTTP \(status), \(data.count) bytes for \(from)-\(to)")
                        }
                        return data.count
                    }
                }
                return try await group.reduce(0, +)
            }
            let seconds = Date().timeIntervalSince(started)
            let rate = Double(received) / seconds / 1e6
            total += Int64(received)
            results[config.name, default: []].append(rate)
            protocols[config.name, default: []].formUnion(delegate.protocols)
            let name = config.name.padding(toLength: 26, withPad: " ", startingAt: 0)
            print(String(format: "  round %d  %@ %6.1f MB/s  (%.2f s)  %@", round + 1, name, rate, seconds,
                         delegate.protocols.sorted().joined(separator: ",")))
            shared.finishTasksAndInvalidate()
        }
    }
    print("median MB/s (MB = 10^6 bytes); traffic \(human(total))")
    for config in configs {
        let values = results[config.name, default: []].sorted()
        let median = values.isEmpty ? 0 : values[values.count / 2]
        let name = config.name.padding(toLength: 26, withPad: " ", startingAt: 0)
        print(String(format: "  %@ median %6.1f  min %6.1f  max %6.1f  %@", name, median, values.first ?? 0,
                     values.last ?? 0, (protocols[config.name] ?? []).sorted().joined(separator: ",")))
    }
}

do {
    switch command {
    case "probe": try await probe()
    case "files": try files()
    case "build": try build()
    case "keygen": try keygen()
    case "public-key": print(try signingKey().publicKey.rawRepresentation.base64EncodedString())
    case "verify": try verify()
    case "missing": try await missing()
    case "install": try await install()
    case "get": try await get()
    default:
        print("usage: soroka-pack files|build|keygen|public-key|verify|missing|install|probe (see Sources/SorokaPack/main.swift)")
    }
} catch {
    stderr("error: \(error)")
    exit(1)
}
