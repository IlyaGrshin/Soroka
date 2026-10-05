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

    /// Removes the call's file (a missing file is not an error).
    public func delete(_ id: UUID) throws {
        do {
            try FileManager.default.removeItem(at: fileURL(id))
        } catch CocoaError.fileNoSuchFile {
        }
    }

    private func fileURL(_ id: UUID) -> URL { directory.appending(path: "\(id.uuidString).json.lzfse") }

    static func compress(_ data: Data) throws -> Data { try (data as NSData).compressed(using: .lzfse) as Data }
    static func decompress(_ data: Data) throws -> Data { try (data as NSData).decompressed(using: .lzfse) as Data }
}
