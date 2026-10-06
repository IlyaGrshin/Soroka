import AppleArchive
import CryptoKit
import Foundation
import System

/// Apple Encrypted Archive (AEA, profile `hkdf_sha256_aesctr_hmac__symmetric__none`: AES-CTR + HMAC with a 256-bit
/// symmetric key) of a pack directory. The container authenticates every segment, so a tampered or truncated archive
/// fails to decrypt. Weights barely compress, hence `compression: none` by default.
public enum PackArchive {
    public enum Compression: String, Sendable, CaseIterable {
        case none, lzfse

        var algorithm: ArchiveCompression { self == .lzfse ? .lzfse : .none }
    }

    /// Fields stored per entry: type, path, link target, data, mode and times (no owner, ACLs or xattrs).
    static let keySet = "TYP,PAT,LNK,DAT,MOD,MTM"

    /// Encrypts `directory`'s contents (paths relative to it) into `archive`.
    public static func create(from directory: URL, to archive: URL, key: SymmetricKey,
                              compression: Compression = .none) throws {
        let context = ArchiveEncryptionContext(profile: .hkdf_sha256_aesctr_hmac__symmetric__none,
                                               compressionAlgorithm: compression.algorithm)
        try context.setSymmetricKey(key)
        try? FileManager.default.removeItem(at: archive)
        guard let file = ArchiveByteStream.fileStream(path: FilePath(archive.path), mode: .writeOnly,
                                                      options: [.create, .truncate], permissions: FilePermissions(rawValue: 0o644)) else {
            throw DeliveryError.extraction(String(localized: "не удалось создать \(archive.lastPathComponent)", bundle: .module))
        }
        defer { try? file.close() }
        guard let encrypted = ArchiveByteStream.encryptionStream(writingTo: file, encryptionContext: context) else {
            throw DeliveryError.extraction(String(localized: "шифрование", bundle: .module, comment: "Archive step that failed"))
        }
        defer { try? encrypted.close() }
        guard let encoder = ArchiveStream.encodeStream(writingTo: encrypted) else { throw DeliveryError.extraction(String(localized: "кодирование", bundle: .module, comment: "Archive step that failed")) }
        guard let keys = ArchiveHeader.FieldKeySet(keySet) else { throw DeliveryError.extraction(String(localized: "поля архива", bundle: .module, comment: "Archive step that failed")) }
        do {
            try encoder.writeDirectoryContents(archiveFrom: FilePath(directory.path), keySet: keys)
            try encoder.close()
            try encrypted.close()
            try file.close()
        } catch {
            throw DeliveryError.extraction(String(localized: "запись архива: \(String(describing: error))", bundle: .module))
        }
    }

    /// Decrypts `archive` and extracts it into `directory` (created if needed). Only regular files and directories
    /// with relative paths inside `directory` are accepted; anything else fails the whole extraction.
    public static func extract(_ archive: URL, to directory: URL, key: SymmetricKey) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        guard let file = ArchiveByteStream.fileStream(path: FilePath(archive.path), mode: .readOnly, options: [],
                                                      permissions: FilePermissions(rawValue: 0o644)) else {
            throw DeliveryError.extraction(String(localized: "не удалось открыть \(archive.lastPathComponent)", bundle: .module))
        }
        defer { try? file.close() }
        guard let context = ArchiveEncryptionContext(from: file) else {
            throw DeliveryError.extraction(String(localized: "это не зашифрованный архив", bundle: .module))
        }
        do { try context.setSymmetricKey(key) } catch { throw DeliveryError.extraction(String(localized: "ключ", bundle: .module, comment: "Archive step that failed: the decryption key")) }
        guard let decrypted = ArchiveByteStream.decryptionStream(readingFrom: file, encryptionContext: context) else {
            throw DeliveryError.extraction(String(localized: "неверный ключ или повреждённый архив", bundle: .module))
        }
        defer { try? decrypted.close() }
        let rejected = RejectedEntries()
        let filter: ArchiveHeader.EntryFilter = { message, path, data in
            guard message == .extractBegin else { return .ok }
            let components = path.components.map(\.string)
            if path.isAbsolute || components.contains("..") {
                rejected.add(path.string)
                return .cancel
            }
            if case .header(let header) = data, let type = header.field(forKey: ArchiveHeader.FieldKey("TYP")) {
                if case .uint(_, let value) = type, value != UInt64(ArchiveHeader.EntryType.regularFile.rawValue),
                   value != UInt64(ArchiveHeader.EntryType.directory.rawValue) {
                    rejected.add(path.string)
                    return .cancel
                }
            }
            return .ok
        }
        guard let decoder = ArchiveStream.decodeStream(readingFrom: decrypted) else {
            throw DeliveryError.extraction(String(localized: "неверный ключ или повреждённый архив", bundle: .module))
        }
        defer { try? decoder.close() }
        guard let extractor = ArchiveStream.extractStream(extractingTo: FilePath(directory.path), selectUsing: filter,
                                                          flags: [.ignoreOperationNotPermitted]) else {
            throw DeliveryError.extraction(String(localized: "распаковка", bundle: .module, comment: "Archive step that failed"))
        }
        do {
            _ = try ArchiveStream.process(readingFrom: decoder, writingTo: extractor)
            try extractor.close()
        } catch {
            try? extractor.close()
            if let path = rejected.first { throw DeliveryError.extraction(String(localized: "недопустимый путь в архиве: \(path)", bundle: .module)) }
            throw DeliveryError.extraction(String(localized: "архив повреждён или ключ не подходит", bundle: .module))
        }
        if let path = rejected.first { throw DeliveryError.extraction(String(localized: "недопустимый путь в архиве: \(path)", bundle: .module)) }
    }

    /// Splits `file` into `<prefix>.000`, `.001`, … of at most `partSize` bytes in `directory`; returns each part's
    /// URL, size and SHA-256.
    public static func split(_ file: URL, into directory: URL, prefix: String, partSize: Int64) throws
        -> [(url: URL, size: Int64, sha256: String)] {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let input = try FileHandle(forReadingFrom: file)
        defer { try? input.close() }
        var parts: [(url: URL, size: Int64, sha256: String)] = []
        let block = 8 << 20
        var index = 0
        while true {
            var hasher = SHA256()
            var written: Int64 = 0
            let url = directory.appending(path: String(format: "%@.%03d", prefix, index))
            var output: FileHandle?
            while written < partSize {
                let want = Int(min(Int64(block), partSize - written))
                guard let data = try input.read(upToCount: want), !data.isEmpty else { break }
                if output == nil {
                    FileManager.default.createFile(atPath: url.path, contents: nil)
                    output = try FileHandle(forWritingTo: url)
                }
                try output?.write(contentsOf: data)
                hasher.update(data: data)
                written += Int64(data.count)
            }
            try output?.close()
            guard written > 0 else { break }
            parts.append((url, written, hasher.finalize().hex))
            index += 1
            if written < partSize { break }
        }
        return parts
    }

    /// SHA-256 of `length` bytes of `file` from `offset`, fed into `hasher`.
    static func hash(_ file: URL, from offset: Int64, length: Int64, into hasher: inout SHA256) throws {
        guard length > 0 else { return }
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(offset))
        var left = length
        while left > 0 {
            guard let data = try handle.read(upToCount: Int(min(left, 8 << 20))), !data.isEmpty else { break }
            hasher.update(data: data)
            left -= Int64(data.count)
        }
    }

    /// Total size of a file or directory tree (regular files' logical sizes, symlinks followed at the top).
    public static func size(of url: URL) -> Int64 {
        let url = url.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else { return 0 }
        guard isDirectory.boolValue else {
            return Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        var total: Int64 = 0
        let keys: Set<URLResourceKey> = [.fileSizeKey, .isRegularFileKey]
        let walker = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys))
        while let item = walker?.nextObject() as? URL {
            guard let values = try? item.resourceValues(forKeys: keys), values.isRegularFile == true else { continue }
            total += Int64(values.fileSize ?? 0)
        }
        return total
    }
}

/// Paths the extraction filter refused (the filter runs on AppleArchive's threads).
private final class RejectedEntries: @unchecked Sendable {
    private let lock = NSLock()
    private var paths: [String] = []

    func add(_ path: String) { lock.withLock { paths.append(path) } }
    var first: String? { lock.withLock { paths.first } }
}

extension Digest {
    var hex: String { map { String(format: "%02x", $0) }.joined() }
}

extension Data {
    /// Bytes of a hex string (even length, no separators); nil if malformed.
    public init?(hex: String) {
        let chars = Array(hex.utf8)
        guard chars.count % 2 == 0 else { return nil }
        var bytes = [UInt8]()
        bytes.reserveCapacity(chars.count / 2)
        func value(_ c: UInt8) -> UInt8? {
            switch c {
            case 48...57: c - 48
            case 65...70: c - 55
            case 97...102: c - 87
            default: nil
            }
        }
        var i = 0
        while i < chars.count {
            guard let hi = value(chars[i]), let lo = value(chars[i + 1]) else { return nil }
            bytes.append(hi << 4 | lo)
            i += 2
        }
        self.init(bytes)
    }

    public var hex: String { map { String(format: "%02x", $0) }.joined() }
}
