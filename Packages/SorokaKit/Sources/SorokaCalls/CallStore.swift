import Compression
import Foundation

/// Compact on-disk storage of call transcripts: one LZFSE-compressed JSON per call (text only).
/// FTS5 search index is the next step (plan: SQLite + FTS5).
public final class CallStore: Sendable {
    public let directory: URL

    public init(directory: URL = URL.applicationSupportDirectory.appending(path: "Soroka/calls")) {
        self.directory = directory
    }

    public func save(_ t: CallTranscript) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let json = try TranscriptExport.render(t, as: .json)
        let url = directory.appending(path: "\(t.id.uuidString).json.lzfse")
        try Self.compress(Data(json.utf8)).write(to: url, options: .atomic)
        return url
    }

    public func load(_ id: UUID) throws -> CallTranscript {
        let data = try Self.decompress(Data(contentsOf: directory.appending(path: "\(id.uuidString).json.lzfse")))
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(CallTranscript.self, from: data)
    }

    public func list() -> [UUID] {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return files.compactMap { UUID(uuidString: $0.replacingOccurrences(of: ".json.lzfse", with: "")) }
    }

    static func compress(_ data: Data) throws -> Data { try (data as NSData).compressed(using: .lzfse) as Data }
    static func decompress(_ data: Data) throws -> Data { try (data as NSData).decompressed(using: .lzfse) as Data }
}
