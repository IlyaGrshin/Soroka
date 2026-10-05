import Foundation
import SQLite3

/// Full-text search over call transcripts (SQLite FTS5, system library). One row per speaker turn,
/// so a hit points to a call, a speaker and a timestamp. Transcripts themselves stay in `CallStore`.
public final class CallIndex: @unchecked Sendable {
    public struct Hit: Sendable, Hashable {
        public var callID: UUID
        public var speaker: String
        public var start: Double
        public var snippet: String

        public init(callID: UUID, speaker: String, start: Double, snippet: String) {
            self.callID = callID
            self.speaker = speaker
            self.start = start
            self.snippet = snippet
        }
    }

    private var db: OpaquePointer?
    private let lock = NSLock()

    public init(url: URL = URL.applicationSupportDirectory.appending(path: "Soroka/calls/index.sqlite")) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard sqlite3_open(url.path, &db) == SQLITE_OK else { throw IndexError.sqlite(message) }
        try exec("""
            PRAGMA journal_mode = WAL;
            CREATE VIRTUAL TABLE IF NOT EXISTS turns USING fts5(
                text, speaker UNINDEXED, call_id UNINDEXED, start UNINDEXED,
                tokenize = 'unicode61 remove_diacritics 2');
            """)
    }

    deinit { sqlite3_close(db) }

    public enum IndexError: Error { case sqlite(String) }

    private var message: String { db.map { String(cString: sqlite3_errmsg($0)) } ?? "no database" }

    private func exec(_ sql: String) throws {
        guard sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK else { throw IndexError.sqlite(message) }
    }

    /// Replaces the call's rows with its current turns.
    public func index(_ t: CallTranscript) throws {
        lock.lock(); defer { lock.unlock() }
        try exec("BEGIN")
        do {
            try run("DELETE FROM turns WHERE call_id = ?", [t.id.uuidString])
            for turn in t.turns {
                try run("INSERT INTO turns (text, speaker, call_id, start) VALUES (?, ?, ?, ?)",
                        [turn.text, t.name(of: turn.speaker), t.id.uuidString, String(turn.start)])
            }
            try exec("COMMIT")
        } catch {
            try? exec("ROLLBACK")
            throw error
        }
    }

    public func remove(_ id: UUID) throws {
        lock.lock(); defer { lock.unlock() }
        try run("DELETE FROM turns WHERE call_id = ?", [id.uuidString])
    }

    /// Drops every indexed turn (all calls deleted).
    public func removeAll() throws {
        lock.lock(); defer { lock.unlock() }
        try exec("DELETE FROM turns")
    }

    /// Prefix search over words of `query` (e.g. "отчёт пятниц" matches "отчёт до пятницы"), newest calls first.
    /// (Ranking by relevance costs O(matches) in FTS5 and blew the 50 ms budget on common words; rowid order is lazy.)
    public func search(_ query: String, limit: Int = 50) throws -> [Hit] {
        let terms = query.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
            .map { "\"\($0.replacingOccurrences(of: "\"", with: ""))\"*" }
        guard !terms.isEmpty else { return [] }
        lock.lock(); defer { lock.unlock() }
        var statement: OpaquePointer?
        let sql = "SELECT call_id, speaker, start, snippet(turns, 0, '[', ']', '…', 12) FROM turns WHERE turns MATCH ? ORDER BY rowid DESC LIMIT ?"
        guard sqlite3_prepare_v2(db, sql, -1, &statement, nil) == SQLITE_OK else { throw IndexError.sqlite(message) }
        defer { sqlite3_finalize(statement) }
        sqlite3_bind_text(statement, 1, terms.joined(separator: " "), -1, Self.transient)
        sqlite3_bind_int(statement, 2, Int32(limit))
        var hits: [Hit] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            guard let id = UUID(uuidString: String(cString: sqlite3_column_text(statement, 0))) else { continue }
            hits.append(Hit(callID: id, speaker: String(cString: sqlite3_column_text(statement, 1)),
                            start: Double(String(cString: sqlite3_column_text(statement, 2))) ?? 0,
                            snippet: String(cString: sqlite3_column_text(statement, 3))))
        }
        return hits
    }

    private func run(_ sql: String, _ values: [String]) throws {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &statement, nil) == SQLITE_OK else { throw IndexError.sqlite(message) }
        defer { sqlite3_finalize(statement) }
        for (i, v) in values.enumerated() { sqlite3_bind_text(statement, Int32(i + 1), v, -1, Self.transient) }
        guard sqlite3_step(statement) == SQLITE_DONE else { throw IndexError.sqlite(message) }
    }

    static let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
}
