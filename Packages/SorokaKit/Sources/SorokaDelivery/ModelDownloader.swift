import CryptoKit
import Foundation
import Synchronization

/// Download progress of one pack (its base archive plus add-on).
public struct DownloadProgress: Sendable, Hashable {
    public var packID: String
    public var receivedBytes: Int64
    public var totalBytes: Int64
    /// Smoothed transfer rate (0 until measured).
    public var bytesPerSecond: Double

    public init(packID: String, receivedBytes: Int64, totalBytes: Int64, bytesPerSecond: Double) {
        self.packID = packID
        self.receivedBytes = receivedBytes
        self.totalBytes = totalBytes
        self.bytesPerSecond = bytesPerSecond
    }

    public var fraction: Double { totalBytes > 0 ? min(1, Double(receivedBytes) / Double(totalBytes)) : 0 }

    /// Seconds left at the current rate; nil before a rate is known.
    public var eta: TimeInterval? {
        bytesPerSecond > 1 ? Double(max(0, totalBytes - receivedBytes)) / bytesPerSecond : nil
    }
}

public enum DeliveryEvent: Sendable, Hashable {
    case started(pack: String, totalBytes: Int64)
    case progress(DownloadProgress)
    case retrying(pack: String, attempt: Int, delaySeconds: Double, reason: String)
    case extracting(pack: String)
    case installed(pack: String, version: String)
    case removed(pack: String)
}

/// Downloads, verifies and installs model packs from the model host.
///
/// - The manifest is used only after its Ed25519 signature checks out.
/// - Archives are fetched part by part into `models/.downloads/<pack>-<version>.aea`; an interrupted download resumes
///   with `Range` from the bytes on disk (re-hashed first), every part's SHA-256 is checked, transient failures
///   are retried with exponential backoff.
/// - Archives are decrypted and extracted into `models/.staging/…`, the file list and sizes are checked, then the
///   directory replaces `models/<pack>` in one rename; `models/installed-packs.json` records what is installed.
/// - `pause()` stops the transfer and keeps the partial file (the next `apply` resumes); `cancel()` deletes it.
public actor ModelDownloader {
    public struct Configuration: Sendable {
        public var baseURL: URL
        /// HMAC key of the host (`soroka-nest-hmac`).
        public var hmacKey: Data
        /// AEA symmetric key of the packs (`soroka-pack-key`), 32 bytes.
        public var packKey: Data
        /// Raw Ed25519 public key that signs the manifest.
        public var manifestPublicKey: Data
        public var appVersion: String
        public var modelsDirectory: URL
        /// `AIModel.deviceArchitectureName` (AOT add-ons); nil = none.
        public var architecture: String?
        /// Model runtime whose pack variants to install ("coreml" unless Core AI is forced, `PackManifest.Pack.runtimes`);
        /// nil = base.
        public var runtime: String?
        public var manifestPath = "manifest/latest.json"
        public var maxRetries = 5
        /// URLSession may use an expensive (hotspot, cellular) or constrained (Low Data Mode) network. Background
        /// updates turn both off: a refused transfer fails with `DeliveryError.restrictedNetwork`, not a retry.
        public var allowsExpensiveNetwork = true
        public var allowsConstrainedNetwork = true
        public var retryBaseDelay = 1.0
        /// Tests: URLProtocol mocks.
        public var protocols: TestProtocols?
        /// Tests: free-space override.
        public var availableSpace: (@Sendable (URL) -> Int64?)?

        public init(baseURL: URL, hmacKey: Data, packKey: Data, manifestPublicKey: Data, appVersion: String,
                    modelsDirectory: URL, architecture: String?) {
            self.baseURL = baseURL
            self.hmacKey = hmacKey
            self.packKey = packKey
            self.manifestPublicKey = manifestPublicKey
            self.appVersion = appVersion
            self.modelsDirectory = modelsDirectory
            self.architecture = architecture
        }

        /// What is missing for downloads to work (empty = ready).
        public var missing: [String] {
            var out: [String] = []
            if hmacKey.isEmpty { out.append(String(localized: "ключ доступа", bundle: .module, comment: "Missing build setting")) }
            if packKey.count != 32 { out.append(String(localized: "ключ пакетов", bundle: .module, comment: "Missing build setting")) }
            if manifestPublicKey.count != 32 { out.append(String(localized: "ключ подписи", bundle: .module, comment: "Missing build setting")) }
            return out
        }
    }

    enum Stop { case pause, cancel }

    public let configuration: Configuration
    let signer: NestSigner
    let session: URLSession
    private var currentTask: URLSessionDataTask?
    private var stop: Stop?

    public init(configuration: Configuration) {
        self.configuration = configuration
        signer = NestSigner(baseURL: configuration.baseURL, hmacKey: configuration.hmacKey,
                            appVersion: configuration.appVersion)
        session = NestSession.make(protocols: configuration.protocols, allowsExpensive: configuration.allowsExpensiveNetwork,
                                   allowsConstrained: configuration.allowsConstrainedNetwork)
    }

    var models: URL { configuration.modelsDirectory }
    var downloads: URL { models.appending(path: ".downloads") }
    var staging: URL { models.appending(path: ".staging") }

    // MARK: Manifest and plan

    /// The signed manifest (verified, or an error — never an unverified one).
    public func fetchManifest() async throws -> PackManifest {
        guard configuration.missing.isEmpty else { throw DeliveryError.notConfigured(configuration.missing.joined(separator: ", ")) }
        let manifest = try await data(configuration.manifestPath)
        let signature = try await data(configuration.manifestPath + ".sig")
        let verified = try ManifestSignature.verify(manifest: manifest, signature: signature,
                                                    publicKey: configuration.manifestPublicKey)
        try ManifestFreshness.accept(verified, in: models)
        return verified
    }

    public func installedPacks() -> InstalledPacks { InstalledPacks.load(from: models) }

    public func plan(_ manifest: PackManifest, wanted: Set<String>) -> InstallPlan {
        InstallPlan.compute(manifest: manifest, wanted: wanted, installed: installedPacks(),
                            architecture: configuration.architecture, appVersion: configuration.appVersion,
                            runtime: configuration.runtime)
    }

    /// Small object (manifest, signature), retried like the archives.
    func data(_ path: String) async throws -> Data {
        var attempt = 0
        while true {
            do {
                let (data, response) = try await session.data(for: signer.request(path))
                _ = try NestSession.check(response, path: path)
                return data
            } catch {
                let error = NestSession.map(error)
                guard NestSession.isRetryable(error), attempt < min(configuration.maxRetries, 2) else { throw error }
                attempt += 1
                try await Task.sleep(for: .seconds(configuration.retryBaseDelay * Double(attempt)))
            }
        }
    }

    // MARK: Apply

    /// Removes unwanted packs, then downloads and installs the plan's steps in order. Throws `.paused` /
    /// `.cancelled` when stopped; calling again resumes.
    /// - Parameter canSwap: asked before an installed pack's files are replaced (an update or add-on, once its archive
    ///   is downloaded, verified and extracted); the swap waits, asking every second, until it answers true, so files
    ///   that engines have open are never replaced under them. nil = swap at once.
    public func apply(_ plan: InstallPlan, events: @escaping @Sendable (DeliveryEvent) -> Void = { _ in },
                      canSwap: (@Sendable () async -> Bool)? = nil) async throws {
        stop = nil
        do {
            for id in plan.removals {
                try remove(id)
                events(.removed(pack: id))
            }
            try checkSpace(plan)
            for step in plan.steps {
                try await install(step, canSwap: canSwap, events: events)
            }
        } catch {
            let stopped = stop
            stop = nil
            switch stopped {
            case .cancel?:
                try? FileManager.default.removeItem(at: downloads)
                throw DeliveryError.cancelled
            case .pause?:
                throw DeliveryError.paused
            case nil:
                throw NestSession.map(error)
            }
        }
    }

    /// Stops the running transfer, keeping what was downloaded.
    public func pause() {
        stop = .pause
        currentTask?.cancel()
    }

    /// Stops the running transfer and deletes partial downloads.
    public func cancel() {
        stop = .cancel
        currentTask?.cancel()
        if currentTask == nil { try? FileManager.default.removeItem(at: downloads) }
    }

    /// Deletes an installed pack and its record (development symlinks are never touched).
    public func remove(_ id: String) throws {
        var record = installedPacks()
        let target = models.appending(path: id)
        if FileManager.default.fileExists(atPath: target.path) {
            try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
            let trash = staging.appending(path: "removed-\(id)-\(UUID().uuidString)")
            try FileManager.default.moveItem(at: target, to: trash)
            try? FileManager.default.removeItem(at: trash)
        }
        record.packs[id] = nil
        try record.save(to: models)
    }

    func checkSpace(_ plan: InstallPlan) throws {
        let needed = plan.requiredFreeBytes
        guard needed > 0 else { return }
        try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        let available = configuration.availableSpace?(models)
            ?? (try? models.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
                .volumeAvailableCapacityForImportantUsage
        // Bytes already downloaded count as available (they are reused).
        let partial = (try? FileManager.default.contentsOfDirectory(at: downloads, includingPropertiesForKeys: nil))?
            .map { PackArchive.size(of: $0) }.reduce(0, +) ?? 0
        if let available, available + partial < needed {
            throw DeliveryError.insufficientSpace(needed: needed, available: available)
        }
    }

    func install(_ step: InstallPlan.Step, canSwap: (@Sendable () async -> Bool)? = nil,
                 events: @escaping @Sendable (DeliveryEvent) -> Void) async throws {
        let pack = step.pack
        let fm = FileManager.default
        try fm.createDirectory(at: downloads, withIntermediateDirectories: true)
        var archives: [(archive: PackManifest.Archive, file: URL)] = []
        if step.includesBase {
            archives.append((pack.archive, downloads.appending(path: "\(pack.id)-\(pack.version).aea")))
        }
        if let addOn = step.addOn {
            archives.append((addOn.archive,
                             downloads.appending(path: "\(pack.id)-\(pack.version).\(addOn.architecture)-\(addOn.version).aea")))
        }
        // Partial downloads of other versions of this pack are useless now.
        let keep = Set(archives.map(\.file.lastPathComponent))
        for stale in (try? fm.contentsOfDirectory(atPath: downloads.path)) ?? []
        where stale.hasPrefix("\(pack.id)-") && !keep.contains(stale) {
            try? fm.removeItem(at: downloads.appending(path: stale))
        }

        let total = archives.map(\.archive.size).reduce(0, +)
        let meter = ProgressMeter(packID: pack.id, total: total, events: events)
        events(.started(pack: pack.id, totalBytes: total))
        var offset: Int64 = 0
        for item in archives {
            meter.base = offset
            try await download(item.archive, to: item.file, packID: pack.id, meter: meter, events: events)
            offset += item.archive.size
        }
        meter.finish()
        try checkStop()

        events(.extracting(pack: pack.id))
        let key = configuration.packKey
        let models = models, staging = staging
        let files = archives.map(\.file)
        let stage = try await Task.detached(priority: .userInitiated) {
            try Self.extract(step, archives: files, key: key, staging: staging)
        }.value
        defer { try? fm.removeItem(at: stage) }
        // A new pack touches nothing in use; an update waits until no session has the old files open.
        if step.kind != .install, let canSwap { try await waitUntil(canSwap) }
        try checkStop()
        try Self.swap(step, stage: stage, models: models)

        var record = installedPacks()
        let installedFiles = (step.includesBase ? pack.files.map(\.path) : record.packs[pack.id]?.files ?? [])
            + (step.addOn?.files.map(\.path) ?? [])
        record.packs[pack.id] = InstalledPacks.Entry(
            id: pack.id, version: pack.version, addOn: step.addOn?.architecture, addOnVersion: step.addOn?.version,
            installedBytes: pack.installedBytes + (step.addOn?.installedBytes ?? 0), files: installedFiles)
        try record.save(to: self.models)
        for file in files { try? fm.removeItem(at: file) }
        events(.installed(pack: pack.id, version: pack.version))
    }

    /// Asks `ready` every second until it answers true; pause and cancel end the wait.
    func waitUntil(_ ready: @Sendable () async -> Bool) async throws {
        while true {
            try checkStop()
            if await ready() { return }
            try await sleep(1)
        }
    }

    /// Extracts into a fresh staging directory and checks every listed entry and its size. Returns the directory;
    /// the caller removes it once swapped (or not).
    static func extract(_ step: InstallPlan.Step, archives: [URL], key: Data, staging: URL) throws -> URL {
        let fm = FileManager.default
        let symmetric = SymmetricKey(data: key)
        let stage = staging.appending(path: "\(step.pack.id)-\(UUID().uuidString)")
        do {
            for archive in archives { try PackArchive.extract(archive, to: stage, key: symmetric) }
            let expected = (step.includesBase ? step.pack.files : []) + (step.addOn?.files ?? [])
            for file in expected {
                let url = stage.appending(path: file.path)
                guard fm.fileExists(atPath: url.path) else { throw DeliveryError.missingFile(file.path) }
                guard PackArchive.size(of: url) == file.size else { throw DeliveryError.sizeMismatch(file.path) }
            }
        } catch {
            try? fm.removeItem(at: stage)
            throw error
        }
        return stage
    }

    /// Puts an extracted `stage` in place: the whole pack directory in one rename, or only the add-on's entries.
    static func swap(_ step: InstallPlan.Step, stage: URL, models: URL) throws {
        let fm = FileManager.default
        let target = models.appending(path: step.pack.id)
        if step.includesBase {
            if fm.fileExists(atPath: target.path) {
                _ = try fm.replaceItemAt(target, withItemAt: stage)
            } else {
                try fm.moveItem(at: stage, to: target)
            }
        } else {
            for file in step.addOn?.files ?? [] {
                let destination = target.appending(path: file.path)
                try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                if fm.fileExists(atPath: destination.path) { try fm.removeItem(at: destination) }
                try fm.moveItem(at: stage.appending(path: file.path), to: destination)
            }
        }
    }

    // MARK: Transfer

    func checkStop() throws {
        switch stop {
        case .pause?: throw DeliveryError.paused
        case .cancel?: throw DeliveryError.cancelled
        case nil: break
        }
    }

    /// Fetches `archive`'s parts into `file`, resuming from its current length.
    func download(_ archive: PackManifest.Archive, to file: URL, packID: String, meter: ProgressMeter,
                  events: @escaping @Sendable (DeliveryEvent) -> Void) async throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: file.path) { fm.createFile(atPath: file.path, contents: nil) }
        if Self.length(of: file) > archive.size { try Self.truncate(file, to: 0) }
        meter.set(Self.length(of: file))
        var partStart: Int64 = 0
        for part in archive.parts {
            let end = partStart + part.size
            var attempt = 0
            var verified = false
            while !verified {
                try checkStop()
                let current = Self.length(of: file)
                do {
                    if current >= end {
                        // Already on disk (resumed download): check it once.
                        var hasher = SHA256()
                        try PackArchive.hash(file, from: partStart, length: part.size, into: &hasher)
                        guard hasher.finalize().hex == part.sha256 else {
                            try Self.truncate(file, to: partStart)
                            meter.set(partStart)
                            throw DeliveryError.checksumMismatch(part.path)
                        }
                        if current > end, part == archive.parts.last { try Self.truncate(file, to: end) }
                        verified = true
                        continue
                    }
                    let resumeFrom = max(0, current - partStart)
                    var hasher = SHA256()
                    try PackArchive.hash(file, from: partStart, length: resumeFrom, into: &hasher)
                    let outcome = try await transfer(part.path, file: file, partStart: partStart, resumeFrom: resumeFrom,
                                                     hasher: hasher, meter: meter)
                    guard Self.length(of: file) == end else {
                        if Self.length(of: file) > end { try Self.truncate(file, to: partStart); meter.set(partStart) }
                        throw DeliveryError.sizeMismatch(part.path)
                    }
                    guard outcome.hasher.finalize().hex == part.sha256 else {
                        try Self.truncate(file, to: partStart)
                        meter.set(partStart)
                        throw DeliveryError.checksumMismatch(part.path)
                    }
                    verified = true
                } catch {
                    try checkStop()
                    let error = NestSession.map(error)
                    guard NestSession.isRetryable(error), attempt < configuration.maxRetries else { throw error }
                    attempt += 1
                    let delay = min(30, configuration.retryBaseDelay * pow(2, Double(attempt - 1)))
                    events(.retrying(pack: packID, attempt: attempt, delaySeconds: delay,
                                     reason: error.localizedDescription))
                    try await sleep(delay)
                    meter.set(Self.length(of: file))
                }
            }
            partStart = end
        }
    }

    /// Backoff sleep that ends early on pause/cancel.
    func sleep(_ seconds: Double) async throws {
        let deadline = ContinuousClock.now + .seconds(seconds)
        while ContinuousClock.now < deadline {
            try checkStop()
            try await Task.sleep(for: .milliseconds(min(250, max(1, Int((deadline - ContinuousClock.now) / .milliseconds(1))))))
        }
    }

    func transfer(_ path: String, file: URL, partStart: Int64, resumeFrom: Int64, hasher: SHA256,
                  meter: ProgressMeter) async throws -> PartReceiver.Outcome {
        let request = try signer.request(path, offset: resumeFrom)
        let receiver = try PartReceiver(file: file, partStart: partStart, resumeFrom: resumeFrom, hasher: hasher) { delta in
            meter.add(delta)
        }
        let task = session.dataTask(with: request)
        currentTask = task
        defer { currentTask = nil }
        try checkStop()
        return try await receiver.run(task)
    }

    static func length(of file: URL) -> Int64 {
        ((try? FileManager.default.attributesOfItem(atPath: file.path))?[.size] as? NSNumber)?.int64Value ?? 0
    }

    static func truncate(_ file: URL, to length: Int64) throws {
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        try handle.truncate(atOffset: UInt64(length))
    }
}

/// Byte counter of one pack's download: smoothed rate, events at most ~5 per second (and on completion).
final class ProgressMeter: Sendable {
    struct State {
        var base: Int64 = 0
        var received: Int64 = 0
        var rate: Double = 0
        var sampleTime: Double = 0
        var sampleBytes: Int64 = 0
        var lastEmit: Double = 0
    }

    let packID: String
    let total: Int64
    let events: @Sendable (DeliveryEvent) -> Void
    private let state = Mutex(State())

    init(packID: String, total: Int64, events: @escaping @Sendable (DeliveryEvent) -> Void) {
        self.packID = packID
        self.total = total
        self.events = events
    }

    static var now: Double { ProcessInfo.processInfo.systemUptime }

    /// Offset of the archive being downloaded within the pack total.
    var base: Int64 {
        get { state.withLock { $0.base } }
        set { state.withLock { $0.base = newValue; $0.received = 0 } }
    }

    /// Bytes of the current archive on disk.
    func set(_ received: Int64) {
        let snapshot = state.withLock { s -> DownloadProgress in
            s.received = received
            s.sampleBytes = s.base + received
            s.sampleTime = Self.now
            return DownloadProgress(packID: packID, receivedBytes: s.base + received, totalBytes: total, bytesPerSecond: s.rate)
        }
        events(.progress(snapshot))
    }

    func add(_ delta: Int64) {
        let snapshot = state.withLock { s -> DownloadProgress? in
            s.received += delta
            let now = Self.now
            let done = s.base + s.received
            if s.sampleTime == 0 { s.sampleTime = now; s.sampleBytes = done }
            let elapsed = now - s.sampleTime
            if elapsed >= 0.5 {
                let instant = Double(done - s.sampleBytes) / elapsed
                s.rate = s.rate == 0 ? instant : 0.7 * s.rate + 0.3 * instant
                s.sampleTime = now
                s.sampleBytes = done
            }
            guard now - s.lastEmit >= 0.2 || done >= total else { return nil }
            s.lastEmit = now
            return DownloadProgress(packID: packID, receivedBytes: done, totalBytes: total, bytesPerSecond: s.rate)
        }
        if let snapshot { events(.progress(snapshot)) }
    }

    func finish() {
        let rate = state.withLock { $0.rate }
        events(.progress(DownloadProgress(packID: packID, receivedBytes: total, totalBytes: total, bytesPerSecond: rate)))
    }
}

/// Rollback protection: a validly signed but *older* manifest (replayed by a proxy or a stale cache) must not
/// downgrade installed packs. The newest accepted `created` time is kept in `models/.manifest-seen`; an older
/// manifest is rejected, an equal or newer one is accepted and recorded.
enum ManifestFreshness {
    static let fileName = ".manifest-seen"

    static func accept(_ manifest: PackManifest, in models: URL) throws {
        guard let created = ISO8601DateFormatter().date(from: manifest.created) else {
            throw DeliveryError.invalidData("manifest: created")
        }
        let url = models.appending(path: fileName)
        if let text = try? String(contentsOf: url, encoding: .utf8),
           let seen = ISO8601DateFormatter().date(from: text.trimmingCharacters(in: .whitespacesAndNewlines)),
           created < seen {
            throw DeliveryError.invalidData(String(localized: "манифест старее уже принятого (\(manifest.created))", bundle: .module))
        }
        try? FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        try? manifest.created.write(to: url, atomically: true, encoding: .utf8)
    }
}
