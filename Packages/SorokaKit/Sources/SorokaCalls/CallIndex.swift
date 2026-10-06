import Foundation
import SQLite3

/// Full-text search over call transcripts (SQLite FTS5, system library). One row per speaker turn,
/// so a hit points to a call, a speaker and a timestamp. Transcripts themselves stay in `CallStore`; the `calls`
/// table keeps each call's `CallMetadata` (JSON) and the modification date of its file, so the calls list is read
/// from here without decoding transcripts (`CallStore.listMetadata(index:)`).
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

    /// How long a statement waits for another connection's lock before failing with SQLITE_BUSY.
    static let busyTimeoutMilliseconds: Int32 = 3_000

    public init(url: URL = URL.applicationSupportDirectory.appending(path: "Soroka/calls/index.sqlite")) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard sqlite3_open(url.path, &db) == SQLITE_OK else { throw IndexError.sqlite(message) }
        // Release, Dev and soroka-bench can open the same file: wait for another writer's lock instead of failing with
        // SQLITE_BUSY (set before the first statement: switching to WAL takes a lock too). `synchronous = NORMAL` is
        // safe with WAL: a crash keeps every committed transaction, only a power loss may drop the last ones (the index
        // is rebuilt from the call files anyway).
        sqlite3_busy_timeout(db, Self.busyTimeoutMilliseconds)
        try exec("""
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            CREATE VIRTUAL TABLE IF NOT EXISTS turns USING fts5(
                text, speaker UNINDEXED, call_id UNINDEXED, start UNINDEXED,
                tokenize = 'unicode61 remove_diacritics 2');
            CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, file_date TEXT NOT NULL, meta TEXT NOT NULL);
            """)
    }

    deinit { sqlite3_close(db) }

    public enum IndexError: Error { case sqlite(String) }

    private var message: String { db.map { String(cString: sqlite3_errmsg($0)) } ?? "no database" }

    private func exec(_ sql: String) throws {
        guard sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK else { throw IndexError.sqlite(message) }
    }

    /// Replaces the call's rows with its current turns and stores its metadata. `fileDate`: modification date of
    /// the call's file in `CallStore` (nil: unknown, the list re-reads the file once to fill it in).
    public func index(_ t: CallTranscript, fileDate: Date? = nil) throws {
        guard !t.isPlaceholder else { throw CallStore.StoreError.placeholder }
        lock.lock(); defer { lock.unlock() }
        try transaction {
            try run("DELETE FROM turns WHERE call_id = ?", [t.id.uuidString])
            try insertTurns(t)
            try upsertMetadata(t, fileDate: fileDate)
        }
    }

    /// Brings stored calls into the index in one transaction (the list's migration/sync path): metadata is
    /// (re)written for every call; turns are inserted only for calls that have none yet (every `CallStore.save` in
    /// the app is followed by `index(_:)`, so existing turns are current).
    public func sync(_ items: [(transcript: CallTranscript, fileDate: Date)]) throws {
        guard !items.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        let withTurns = try indexedCallIDs()
        try transaction {
            for (t, date) in items where !t.isPlaceholder {
                if !withTurns.contains(t.id) { try insertTurns(t) }
                try upsertMetadata(t, fileDate: date)
            }
        }
    }

    private func transaction(_ body: () throws -> Void) throws {
        try exec("BEGIN")
        do {
            try body()
            try exec("COMMIT")
        } catch {
            try? exec("ROLLBACK")
            throw error
        }
    }

    private func insertTurns(_ t: CallTranscript) throws {
        for turn in t.turns {
            try run("INSERT INTO turns (text, speaker, call_id, start) VALUES (?, ?, ?, ?)",
                    [turn.text, t.name(of: turn.speaker), t.id.uuidString, String(turn.start)])
        }
    }

    private func upsertMetadata(_ t: CallTranscript, fileDate: Date?) throws {
        let meta = try Self.encoder.encode(CallMetadata(t))
        try run("INSERT OR REPLACE INTO calls (id, file_date, meta) VALUES (?, ?, ?)",
                [t.id.uuidString, String(fileDate?.timeIntervalSinceReferenceDate ?? 0), String(decoding: meta, as: UTF8.self)])
    }

    /// Calls that have rows in `turns` (one scan: `call_id` is not indexed in FTS5).
    private func indexedCallIDs() throws -> Set<UUID> {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT DISTINCT call_id FROM turns", -1, &statement, nil) == SQLITE_OK else {
            throw IndexError.sqlite(message)
        }
        defer { sqlite3_finalize(statement) }
        var ids = Set<UUID>()
        while sqlite3_step(statement) == SQLITE_ROW {
            if let id = UUID(uuidString: String(cString: sqlite3_column_text(statement, 0))) { ids.insert(id) }
        }
        return ids
    }

    public func remove(_ id: UUID) throws {
        lock.lock(); defer { lock.unlock() }
        try run("DELETE FROM turns WHERE call_id = ?", [id.uuidString])
        try run("DELETE FROM calls WHERE id = ?", [id.uuidString])
    }

    /// Drops every indexed turn (all calls deleted).
    public func removeAll() throws {
        lock.lock(); defer { lock.unlock() }
        try exec("DELETE FROM turns; DELETE FROM calls")
    }

    /// Stored metadata of every indexed call with the file date it was indexed from (unordered).
    public func metadata() throws -> [(meta: CallMetadata, fileDate: Date)] {
        lock.lock(); defer { lock.unlock() }
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT file_date, meta FROM calls", -1, &statement, nil) == SQLITE_OK else {
            throw IndexError.sqlite(message)
        }
        defer { sqlite3_finalize(statement) }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var out: [(CallMetadata, Date)] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            let date = Double(String(cString: sqlite3_column_text(statement, 0))) ?? 0
            let bytes = Data(bytes: sqlite3_column_blob(statement, 1), count: Int(sqlite3_column_bytes(statement, 1)))
            // A row from a newer/older schema that no longer decodes is simply rebuilt from its file.
            guard let meta = try? decoder.decode(CallMetadata.self, from: bytes) else { continue }
            out.append((meta, Date(timeIntervalSinceReferenceDate: date)))
        }
        return out
    }

    private static let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        return e
    }()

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
