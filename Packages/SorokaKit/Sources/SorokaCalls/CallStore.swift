import Compression
import Foundation

/// Compact on-disk storage of call transcripts: one LZFSE-compressed JSON per call (text only).
/// Search lives in `CallIndex` (SQLite FTS5); callers keep the two in sync on save/delete.
public final class CallStore: Sendable {
    public let directory: URL

    public init(directory: URL = URL.applicationSupportDirectory.appending(path: "Soroka/calls")) {
        self.directory = directory
    }

    public enum StoreError: Error, LocalizedError {
        /// A list placeholder (`CallMetadata.placeholder`, no segments) must not overwrite the stored transcript.
        case placeholder

        public var errorDescription: String? { "Расшифровка ещё не загружена" }
    }

    /// Writes (or overwrites, e.g. after a rename) the call's file atomically.
    @discardableResult
    public func save(_ t: CallTranscript) throws -> URL {
        guard !t.isPlaceholder else { throw StoreError.placeholder }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        let url = url(for: t.id)
        try Self.compress(encoder.encode(t)).write(to: url, options: .atomic)
        return url
    }

    public func load(_ id: UUID) throws -> CallTranscript {
        let data = try Self.decompress(Data(contentsOf: url(for: id)))
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(CallTranscript.self, from: data)
    }

    public func list() -> [UUID] {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return files.compactMap(Self.id(fileName:))
    }

    /// Stored calls with their files' modification dates (one directory read, no file is opened).
    public func listWithDates() -> [UUID: Date] {
        let urls = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
        var out: [UUID: Date] = [:]
        for url in urls {
            guard let id = Self.id(fileName: url.lastPathComponent) else { continue }
            out[id] = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        }
        return out
    }

    /// Modification date of the call's file (what `CallIndex.index(_:fileDate:)` expects).
    public func fileDate(_ id: UUID) -> Date? {
        try? url(for: id).resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
    }

    /// Metadata of every stored call, newest first, without decoding transcripts: read from the index, which is
    /// brought in sync with the files first (calls missing from it or whose file changed since — e.g. files written
    /// before the index kept metadata — are decoded once and re-indexed; rows without a file are dropped).
    /// Without an index every file is decoded. Blocking (disk + SQLite): call it off the main thread.
    public func listMetadata(index: CallIndex?) -> [CallMetadata] {
        let files = listWithDates()
        var out: [CallMetadata] = []
        out.reserveCapacity(files.count)
        guard let index, let rows = try? index.metadata() else {
            return files.keys.compactMap { try? CallMetadata(load($0)) }.sorted { $0.startedAt > $1.startedAt }
        }
        var indexed: [UUID: (meta: CallMetadata, fileDate: Date)] = [:]
        for row in rows { indexed[row.meta.id] = row }
        var stale: [(transcript: CallTranscript, fileDate: Date)] = []
        for (id, date) in files {
            if let row = indexed[id], abs(row.fileDate.timeIntervalSince(date)) < 0.001 {
                out.append(row.meta)
            } else if let t = try? load(id) {
                stale.append((t, date))
                out.append(CallMetadata(t))
            }
        }
        try? index.sync(stale)
        for id in indexed.keys where files[id] == nil { try? index.remove(id) }
        return out.sorted { $0.startedAt > $1.startedAt }
    }

    public func url(for id: UUID) -> URL { directory.appending(path: "\(id.uuidString)\(Self.fileExtension)") }

    private static let fileExtension = ".json.lzfse"

    /// The call a file in `directory` belongs to (nil for other files).
    private static func id(fileName: String) -> UUID? {
        UUID(uuidString: fileName.replacingOccurrences(of: fileExtension, with: ""))
    }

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

    static func compress(_ data: Data) throws -> Data { try (data as NSData).compressed(using: .lzfse) as Data }
    static func decompress(_ data: Data) throws -> Data { try (data as NSData).decompressed(using: .lzfse) as Data }
}
