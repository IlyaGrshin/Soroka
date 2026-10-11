import Foundation
import SorokaCalls

/// Stored calls: the transcript files (`CallStore`, the source of truth) and their search index (`CallIndex`), kept in
/// sync in this one place. Only a failed file operation throws: an index update that fails is repaired by the next
/// `list()`, which re-indexes calls whose file changed and drops rows without a file. Blocking file and SQLite I/O;
/// the post-call save and the list run off the main thread.
final class CallArchive: Sendable {
    private let store = CallStore()
    private let index = try? CallIndex()

    /// The transcripts' folder (the index lives there too).
    var directory: URL { store.directory }

    /// Number of stored calls and their total size on disk, in bytes.
    func usage() -> (count: Int, bytes: Int64) { store.usage() }

    /// List placeholders (`CallMetadata.placeholder`, no segments) of every stored call, newest first.
    func list() -> [CallTranscript] { store.listMetadata(index: index).map(\.placeholder) }

    func load(_ id: UUID) throws -> CallTranscript { try store.load(id) }

    /// Writes a new or edited transcript, then indexes it with its file's date (the list then needn't re-read it).
    func save(_ transcript: CallTranscript) throws {
        try store.save(transcript)
        try? index?.index(transcript, fileDate: store.fileDate(transcript.id))
    }

    func delete(_ id: UUID) throws {
        try store.delete(id)
        try? index?.remove(id)
    }

    func deleteAll() throws {
        try store.deleteAll()
        try? index?.removeAll()
    }

    /// Search hits for `query`; none for a blank query or without an index.
    func search(_ query: String) -> [CallIndex.Hit] {
        query.trimmingCharacters(in: .whitespaces).isEmpty ? [] : ((try? index?.search(query)) ?? [])
    }
}
