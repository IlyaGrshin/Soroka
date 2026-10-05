import Compression
import Foundation

/// Compact on-disk storage of call transcripts: one LZFSE-compressed JSON per call (text only).
/// Search lives in `CallIndex` (SQLite FTS5); callers keep the two in sync on save/delete.
public final class CallStore: Sendable {
    public let directory: URL

    public init(directory: URL = URL.applicationSupportDirectory.appending(path: "Soroka/calls")) {
        self.directory = directory
    }

    /// Writes (or overwrites, e.g. after a rename) the call's file atomically.
    @discardableResult
    public func save(_ t: CallTranscript) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        let url = fileURL(t.id)
        try Self.compress(encoder.encode(t)).write(to: url, options: .atomic)
        return url
    }

    public func load(_ id: UUID) throws -> CallTranscript {
        let data = try Self.decompress(Data(contentsOf: fileURL(id)))
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(CallTranscript.self, from: data)
    }

    public func list() -> [UUID] {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return files.compactMap { UUID(uuidString: $0.replacingOccurrences(of: ".json.lzfse", with: "")) }
    }

    public func url(for id: UUID) -> URL { directory.appending(path: "\(id.uuidString).json.lzfse") }

    /// Deletes one stored call (no error if it is already gone).
    public func delete(_ id: UUID) throws {
        let url = url(for: id)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        try FileManager.default.removeItem(at: url)
    }

    /// Deletes every stored call transcript; other files in the directory (the search index) are left alone.
    public func deleteAll() throws {
        for id in list() { try delete(id) }
    }

    /// Number of stored calls and their total size on disk, in bytes.
    public func usage() -> (count: Int, bytes: Int64) {
        let ids = list()
        let bytes = ids.reduce(Int64(0)) { sum, id in
            let size = (try? url(for: id).resourceValues(forKeys: [.totalFileAllocatedSizeKey]).totalFileAllocatedSize) ?? 0
            return sum + Int64(size)
        }
        return (ids.count, bytes)
    }

    private func fileURL(_ id: UUID) -> URL { url(for: id) }

    static func compress(_ data: Data) throws -> Data { try (data as NSData).compressed(using: .lzfse) as Data }
    static func decompress(_ data: Data) throws -> Data { try (data as NSData).decompressed(using: .lzfse) as Data }
}
