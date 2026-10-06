import Foundation

/// Fans one audio stream out to several consumers (each gets every chunk, in order).
public enum AudioTee {
    public static func split(_ source: AsyncStream<AudioChunk>, into count: Int) -> [AsyncStream<AudioChunk>] {
        let pairs = (0..<count).map { _ in AsyncStream<AudioChunk>.makeStream() }
        Task.detached(priority: .userInitiated) {
            for await chunk in source { for pair in pairs { pair.continuation.yield(chunk) } }
            for pair in pairs { pair.continuation.finish() }
        }
        return pairs.map(\.stream)
    }
}

/// Spools a channel to a temporary raw float32 file for the post-call pass; deleted after use.
/// Audio is never kept after the transcript is produced (plan: text-only storage).
public final class TemporaryAudioSpool: @unchecked Sendable {
    public let url: URL
    private let handle: FileHandle

    public init() throws {
        url = FileManager.default.temporaryDirectory.appending(path: "soroka-call-\(UUID().uuidString).f32")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
    }

    public func consume(_ chunks: AsyncStream<AudioChunk>) async {
        for await chunk in chunks {
            chunk.samples.withUnsafeBytes { try? handle.write(contentsOf: Data($0)) }
        }
        try? handle.close()
    }

    /// The spooled audio. The file is memory-mapped (clean, file-backed pages), so the only resident copy is the
    /// returned array — not a read buffer plus the array. Blocking I/O: call it off the main thread.
    public func samples() throws -> [Float] {
        try Data(contentsOf: url, options: .alwaysMapped).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    public func delete() {
        try? FileManager.default.removeItem(at: url)
    }
}
