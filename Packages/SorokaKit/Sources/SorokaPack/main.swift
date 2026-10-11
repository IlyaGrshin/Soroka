import CryptoKit
import Foundation
import SorokaDelivery
import SorokaNest

// soroka-pack: builds the downloadable model packs (Tools/pack_models.sh wraps it with the keychain and wrangler).
//
//   soroka-pack files   [--models DIR] [--catalog packs.json]
//   soroka-pack build   --models DIR --out DIR [--catalog F] [--prefix P] [--compression none|lzfse] [--part-mib 95]
//                       [--previous manifest.json] [--force] [--no-legacy]
//                       packs.json files → each pack's `runtimes.coreml` variant; the legacy base entries (Core AI files
//                       for apps up to 0.2.3 on macOS 27) are copied unchanged from --previous (default: the last
//                       built manifest in --out, i.e. the published one); --no-legacy only for a fresh test prefix
//                       env SOROKA_PACK_KEY (hex, 32 bytes), SOROKA_MANIFEST_SIGNING_KEY (base64 raw Ed25519)
//   soroka-pack keygen  pack|signing              new key on stdout (pipe it into `security add-generic-password`)
//   soroka-pack public-key                        public key of SOROKA_MANIFEST_SIGNING_KEY (base64, for project.yml)
//   soroka-pack verify  --manifest F [--sig F] --public-key B64
//   soroka-pack missing --base URL --manifest F   parts not on the host yet (env SOROKA_NEST_HMAC)
//   soroka-pack get     --base URL --path P [--offset N]   one signed request (env SOROKA_NEST_HMAC)
//   soroka-pack install --base URL --models DIR --languages ru,en --public-key B64 [--manifest-path P]
//                       [--app-version V]     real download through ModelDownloader (env SOROKA_NEST_HMAC, SOROKA_PACK_KEY)
//   soroka-pack probe   --base URL [--path P] [--slices 2,4,8] [--repeats 3]   download throughput: one request vs N
//                       concurrent ranges of one part (read-only GETs; env SOROKA_NEST_HMAC)
//
// Unknown options and an option without a value are errors. Secrets come only from the environment and are never
// printed (except by `keygen`, whose output is meant for a pipe).

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

let command = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "help"

/// What a command accepts: `--name value` options, `--name` flags, and whether it takes plain arguments.
struct CommandSpec {
    var options: Set<String> = []
    var flags: Set<String> = []
    var positional = false
}

let commands: [String: CommandSpec] = [
    "files": CommandSpec(options: ["models", "catalog"]),
    "build": CommandSpec(options: ["models", "out", "catalog", "prefix", "compression", "part-mib", "previous"],
                         flags: ["force", "no-legacy"]),
    "keygen": CommandSpec(positional: true),
    "public-key": CommandSpec(),
    "verify": CommandSpec(options: ["manifest", "sig", "public-key"]),
    "missing": CommandSpec(options: ["base", "manifest"]),
    "get": CommandSpec(options: ["base", "path", "offset"]),
    "install": CommandSpec(options: ["base", "models", "languages", "public-key", "manifest-path", "app-version"]),
    "probe": CommandSpec(options: ["base", "path", "slices", "repeats"]),
]

struct ParsedArguments {
    var options: [String: String] = [:]
    var flags: Set<String> = []
    var positional: [String] = []
}

/// Parses `tokens` against `spec`: an unknown `--name`, an option whose value is missing (or is another `--name`),
/// and a plain argument the command does not take are errors.
func parse(_ tokens: [String], spec: CommandSpec) throws -> ParsedArguments {
    var parsed = ParsedArguments()
    var i = 0
    while i < tokens.count {
        let token = tokens[i]
        i += 1
        guard token.hasPrefix("--") else {
            guard spec.positional else { throw Failure("unexpected argument \(token)") }
            parsed.positional.append(token)
            continue
        }
        let name = String(token.dropFirst(2))
        if spec.flags.contains(name) {
            parsed.flags.insert(name)
        } else if spec.options.contains(name) {
            guard i < tokens.count, !tokens[i].hasPrefix("--") else { throw Failure("\(token) needs a value") }
            parsed.options[name] = tokens[i]
            i += 1
        } else {
            throw Failure("unknown option \(token) for \(command)")
        }
    }
    return parsed
}

let arguments: ParsedArguments = {
    guard let spec = commands[command] else { return ParsedArguments() } // help
    do {
        return try parse(Array(CommandLine.arguments.dropFirst(2)), spec: spec)
    } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
    }
}()

func option(_ name: String) -> String? {
    assert(commands[command]?.options.contains(name) ?? false, "--\(name) is not declared for \(command)")
    return arguments.options[name]
}

func flag(_ name: String) -> Bool {
    assert(commands[command]?.flags.contains(name) ?? false, "--\(name) is not declared for \(command)")
    return arguments.flags.contains(name)
}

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
    return hasher.finalize().hex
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

// MARK: - Commands

func files() throws {
    let models = option("models").map(expand) ?? defaultModels()
    var total: Int64 = 0
    for spec in try catalog().packs {
        let list = try spec.resolveFiles(in: models)
        let sizes = list.map { PackArchive.size(of: models.appending(path: $0)) }
        let size = sizes.reduce(0, +)
        total += size
        print("\(spec.id)\t\(human(size))\t(\(spec.title))")
        for (file, bytes) in zip(list, sizes) { print("  \(human(bytes))\t\(file)") }
    }
    print("total\t\(human(total))")
}

/// Version of a variant's file set: content hashes of every entry, after a `runtime <name>` line (so a variant never
/// shared a version with a legacy base; unchanged files keep the version they were published with).
func filesVersion(of list: [String], in models: URL, runtime: String) throws -> String {
    let listing = ["runtime \(runtime)"] + (try list.map { "\($0) \(try contentHash(models.appending(path: $0)))" })
    return String(SHA256.hash(data: Data(listing.joined(separator: "\n").utf8)).hex.prefix(16))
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

/// `minAppVersion` of the legacy base of a pack that has none (new since 0.2.5): apps up to 0.2.3 then report that the
/// pack needs a newer app instead of installing files they cannot load.
let legacyBlockedVersion = "99.0.0"

/// The legacy base of `id` (Core AI files for apps up to 0.2.3 on macOS 27, frozen since 0.2.5) from `previous` (a
/// pack whose top-level fields are that base), or a placeholder pointing at `variant` that those apps refuse
/// (`legacyBlockedVersion`).
func legacyBase(_ id: String, previous: PackManifest?, variant: PackManifest.Variant) -> PackManifest.Pack {
    if let old = previous?.pack(id) { return old }
    stderr("\(id): no legacy base in the previous manifest; old apps will be asked to update for it")
    return PackManifest.Pack(id: id, title: id, version: variant.version, minAppVersion: legacyBlockedVersion,
                             installedBytes: variant.installedBytes, files: variant.files, archive: variant.archive)
}

func build() throws {
    let models = expand(try required("models"))
    let out = expand(try required("out"))
    let prefix = option("prefix").map { $0.hasSuffix("/") || $0.isEmpty ? $0 : $0 + "/" } ?? ""
    let compression = PackArchive.Compression(rawValue: option("compression") ?? "none") ?? .none
    let partSize = Int64(option("part-mib").flatMap(Int.init) ?? 95) << 20
    guard partSize <= 95 << 20 else { throw Failure("--part-mib must be ≤ 95 (Cloudflare API request body limit is 100 MB)") }
    let key = try packKey()
    let signer = try signingKey()
    let manifestURL = out.appending(path: "\(prefix)manifest/latest.json")
    let previousURL = option("previous").map(expand) ?? manifestURL
    // The published manifest: its legacy base entries are copied as they are (they must outlive Core AI for apps up to
    // 0.2.3 on macOS 27), its unchanged variants reused. Without it the base entries would be lost: refuse, unless
    // --no-legacy (a fresh test prefix).
    let previous: PackManifest?
    if let data = try? Data(contentsOf: previousURL) {
        previous = try JSONDecoder().decode(PackManifest.self, from: data)
    } else if flag("no-legacy") {
        previous = nil
    } else {
        throw Failure("no previous manifest at \(previousURL.path): its legacy Core AI entries would be lost "
                      + "(apps up to 0.2.3 on macOS 27 install them). Pass --previous <published latest.json>, "
                      + "or --no-legacy for a fresh test prefix.")
    }
    let stage = out.appending(path: ".stage")
    try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: stage) }

    let runtime = PackManifest.runtime
    var packs: [PackManifest.Pack] = []
    for spec in try catalog().packs {
        let entries = try spec.resolveFiles(in: models)
        stderr("\(spec.id): hashing \(entries.count) entries…")
        let version = try filesVersion(of: entries, in: models, runtime: runtime)
        let variant: PackManifest.Variant
        if !flag("force"), var reused = previous?.pack(spec.id)?.runtimes?[runtime], reused.version == version {
            stderr("\(spec.id) [\(runtime)]: unchanged (\(version)), reusing")
            reused.minAppVersion = spec.minAppVersion
            variant = reused
        } else {
            stderr("\(spec.id) [\(runtime)]: archiving \(version)…")
            let built = try archive(entries, from: models, name: "\(spec.id).\(runtime)", version: version,
                                    prefix: prefix, out: out, stage: stage, key: key, compression: compression,
                                    partSize: partSize)
            variant = PackManifest.Variant(version: version, installedBytes: built.files.map(\.size).reduce(0, +),
                                           files: built.files, archive: built.archive, minAppVersion: spec.minAppVersion)
        }
        var runtimes = previous?.pack(spec.id)?.runtimes ?? [:] // other variants, if any, stay as published
        runtimes[runtime] = variant
        let base = legacyBase(spec.id, previous: previous, variant: variant)
        packs.append(PackManifest.Pack(
            id: spec.id, title: spec.title, detail: spec.detail, titles: spec.titles, details: spec.details,
            languages: spec.languages, required: spec.required,
            version: base.version, minAppVersion: base.minAppVersion, installedBytes: base.installedBytes,
            files: base.files, archive: base.archive, addOns: base.addOns, runtimes: runtimes))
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
        let legacy = pack.minAppVersion == legacyBlockedVersion ? "placeholder (app ≥ \(legacyBlockedVersion))"
            : "\(pack.version) frozen, \(pack.archive.parts.count) part(s)"
        print("\(pack.id)\tlegacy base: \(legacy)")
        for (name, variant) in (pack.runtimes ?? [:]).sorted(by: { $0.key < $1.key }) {
            print("  [\(name)]\t\(variant.version)\tdownload \(human(variant.archive.size)) "
                  + "(\(variant.archive.parts.count) part(s)), installed \(human(variant.installedBytes)), "
                  + "app ≥ \(variant.minAppVersion ?? pack.minAppVersion)")
        }
    }
    print("manifest: \(manifestURL.path)")
}

func keygen() throws {
    switch arguments.positional.first {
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

/// `--base` and the host's HMAC key (env SOROKA_NEST_HMAC).
func nestAccess() throws -> (base: URL, hmac: Data) {
    guard let base = URL(string: try required("base")) else { throw Failure("bad --base") }
    guard let hmac = Data(hex: try env("SOROKA_NEST_HMAC")) else { throw Failure("SOROKA_NEST_HMAC must be hex") }
    return (base, hmac)
}

func nestSigner() throws -> NestSigner {
    let access = try nestAccess()
    return NestSigner(baseURL: access.base, hmacKey: access.hmac, appVersion: "0-pack")
}

func missing() async throws {
    let signer = try nestSigner()
    let manifest = try JSONDecoder().decode(PackManifest.self, from: Data(contentsOf: expand(try required("manifest"))))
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
    let signer = try nestSigner()
    let request = try signer.request(try required("path"), offset: Int64(option("offset") ?? "0") ?? 0)
    let (data, response) = try await URLSession(configuration: .ephemeral).data(for: request)
    let http = response as? HTTPURLResponse
    print("status \(http?.statusCode ?? 0) content-range \(http?.value(forHTTPHeaderField: "Content-Range") ?? "-") bytes \(data.count) sha256 \(SHA256.hash(data: data).hex)")
}

func install() async throws {
    let (base, hmac) = try nestAccess()
    guard let pack = Data(hex: try env("SOROKA_PACK_KEY")) else { throw Failure("SOROKA_PACK_KEY must be hex") }
    guard let publicKey = Data(base64Encoded: try required("public-key")) else { throw Failure("bad --public-key") }
    var configuration = ModelDownloader.Configuration(
        baseURL: base, hmacKey: hmac, packKey: pack, manifestPublicKey: publicKey,
        appVersion: option("app-version") ?? "9.9.9", modelsDirectory: expand(try required("models")))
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
    let signer = try nestSigner()
    func makeSession(_ delegate: ProtocolProbe) -> URLSession {
        // Same configuration as the app's downloads: ephemeral, no cache or cookies.
        URLSession(configuration: .nest(timeout: 60), delegate: delegate, delegateQueue: nil)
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
        let parts = manifest.packs.flatMap { ($0.runtimes ?? [:]).values.map(\.archive) }.flatMap(\.parts)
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
