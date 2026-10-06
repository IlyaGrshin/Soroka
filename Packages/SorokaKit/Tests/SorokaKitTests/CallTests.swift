import Foundation
import SQLite3
import Testing
@testable import SorokaCalls

@Suite struct CallTests {
    let transcript = CallTranscript(
        startedAt: Date(timeIntervalSince1970: 0), duration: 75, app: "Zoom", language: .ru, engine: "test",
        segments: [
            TranscriptSegment(speaker: .others, start: 4, end: 6, text: "Как дела?"),
            TranscriptSegment(speaker: .me, start: 0, end: 2, text: "Привет."),
            TranscriptSegment(speaker: .me, start: 2.5, end: 3.5, text: "Начнём."),
        ])

    @Test func segmentsSortedAndTurnsMerged() {
        #expect(transcript.segments.map(\.start) == [0, 2.5, 4])
        #expect(transcript.turns.count == 2)
        #expect(transcript.turns[0].text == "Привет. Начнём.")
    }

    @Test func exports() throws {
        let srt = try TranscriptExport.render(transcript, as: .srt)
        let me = Speaker.me.label, others = Speaker.others.label
        #expect(srt.hasPrefix("1\n00:00:00,000 --> 00:00:02,000\n\(me): Привет."))
        let vtt = try TranscriptExport.render(transcript, as: .vtt)
        #expect(vtt.contains("00:00:04.000 --> 00:00:06.000\n<v \(others)>Как дела?"))
        #expect(try TranscriptExport.render(transcript, as: .markdown).contains("**\(me)** [00:00]: Привет. Начнём."))
        #expect(TranscriptExport.clock(3725) == "1:02:05")
    }

    @Test func storeRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "soroka-calls-\(UUID().uuidString)")
        let store = CallStore(directory: dir)
        _ = try store.save(transcript)
        let back = try store.load(transcript.id)
        #expect(back.segments == transcript.segments)
        #expect(store.list() == [transcript.id])
        #expect(store.usage().count == 1 && store.usage().bytes > 0)
        try store.deleteAll()
        #expect(store.list().isEmpty)
        #expect(store.usage().bytes == 0)
        try store.delete(transcript.id) // already gone: no error
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func diarizationSplitsOthers() {
        var t = CallTranscript(startedAt: Date(), duration: 10, app: nil, language: .ru, engine: "test", segments: [
            TranscriptSegment(speaker: .others, start: 0, end: 2, text: "А."),
            TranscriptSegment(speaker: .me, start: 2, end: 3, text: "Я."),
            TranscriptSegment(speaker: .others, start: 3, end: 5, text: "Б."),
            TranscriptSegment(speaker: .others, start: 6, end: 8, text: "В."),
        ])
        t.applyDiarization([(0, 2.2, 7), (3, 5, 3), (5.8, 8, 7)])
        #expect(t.segments.map(\.speaker) == [.remote(0), .me, .remote(1), .remote(0)])
        #expect(t.turns.map(\.speaker.label) == [Speaker.remote(0), .me, .remote(1), .remote(0)].map(\.label))
        #expect(Speaker.remote(1).label != Speaker.remote(0).label)
    }

    @Test func fullTextSearchFindsTurnsByWordPrefix() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "soroka-index-\(UUID().uuidString).sqlite")
        let index = try CallIndex(url: url)
        let t = CallTranscript(startedAt: Date(), duration: 60, app: "Zoom", language: .ru, engine: "test", segments: [
            TranscriptSegment(speaker: .me, start: 1, end: 3, text: "Нужно отправить отчёт до пятницы."),
            TranscriptSegment(speaker: .remote(0), start: 10, end: 12, text: "Let's discuss the release plan."),
        ])
        try index.index(t)
        let hits = try index.search("отчёт пятниц")
        #expect(hits.count == 1)
        #expect(hits.first?.callID == t.id)
        #expect(hits.first?.speaker == Speaker.me.label)
        #expect(try index.search("release").first?.start == 10)
        #expect(try index.search("несуществующее").isEmpty)
        try index.index(t) // re-indexing replaces rows
        #expect(try index.search("отчёт").count == 1)
        try index.removeAll()
        #expect(try index.search("отчёт").isEmpty)
        try? FileManager.default.removeItem(at: url)
    }

    @Test func renameSpeakerAndTitlePersist() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "soroka-calls-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = CallStore(directory: dir)
        var t = transcript
        #expect(t.speakers == [.me, .others])
        #expect(t.displayTitle == "Zoom")
        t.rename(.others, to: "  Анна ")
        t.title = "Планёрка"
        try store.save(t)
        let back = try store.load(t.id)
        #expect(back.name(of: .others) == "Анна")
        #expect(back.name(of: .me) == Speaker.me.label)
        #expect(back.displayTitle == "Планёрка")
        #expect(back.segments == t.segments) // segments keep their speakers; only display names change
        var reset = back
        reset.rename(.others, to: Speaker.others.label)
        reset.rename(.me, to: " ")
        #expect(reset.speakerNames.isEmpty)
    }

    @Test func namesAndTitlesAreLimitedAndUnique() {
        var t = transcript
        t.rename(.others, to: String(repeating: "Б", count: 200))
        #expect(t.name(of: .others).count == CallTranscript.maxSpeakerNameLength)
        t.retitle("  " + String(repeating: "т", count: 500) + " ")
        #expect(t.title?.count == CallTranscript.maxTitleLength)
        t.retitle("   ")
        #expect(t.title == nil)

        t.rename(.others, to: "Анна")
        #expect(t.speaker(named: "анна", other: .me) == .others)
        #expect(t.speaker(named: Speaker.me.label, other: .others) == .me)
        #expect(t.speaker(named: "Анна", other: .others) == nil) // own name
        #expect(t.speaker(named: Speaker.others.label, other: .others) == nil) // own default label
        #expect(t.speaker(named: "Олег", other: .others) == nil)
        #expect(t.speaker(named: " ", other: .others) == nil)
    }

    @Test func filesWithoutNewFieldsStayReadable() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "soroka-calls-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let id = UUID()
        let legacy = """
            {"app":"Zoom","duration":75,"engine":"test","id":"\(id.uuidString)","language":"ru",
             "segments":[{"end":2,"speaker":{"me":{}},"start":0,"text":"Привет."}],"startedAt":"1970-01-01T00:00:00Z"}
            """
        try CallStore.compress(Data(legacy.utf8)).write(to: dir.appending(path: "\(id.uuidString).json.lzfse"))
        let t = try CallStore(directory: dir).load(id)
        #expect(t.title == nil)
        #expect(t.speakerNames.isEmpty)
        #expect(t.turns.first?.text == "Привет.")
    }

    @Test func deleteRemovesFile() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "soroka-calls-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = CallStore(directory: dir)
        try store.save(transcript)
        try store.delete(transcript.id)
        #expect(store.list().isEmpty)
        try store.delete(transcript.id) // already gone: no error
    }

    @Test func exportsUseRenamedSpeakers() throws {
        var t = transcript
        t.rename(.me, to: "Илья")
        t.rename(.others, to: "Анна")
        t.title = "Планёрка"
        let md = try TranscriptExport.render(t, as: .markdown)
        #expect(md.hasPrefix("# Планёрка"))
        #expect(md.contains("**Илья** [00:00]: Привет. Начнём."))
        #expect(md.contains("**Анна** [00:04]: Как дела?"))
        #expect(try TranscriptExport.render(t, as: .text).contains("[00:04] Анна: Как дела?"))
        #expect(try TranscriptExport.render(t, as: .srt).contains("Илья: Привет."))
        #expect(try TranscriptExport.render(t, as: .vtt).contains("<v Анна>Как дела?"))
        let json = try JSONSerialization.jsonObject(with: Data(TranscriptExport.render(t, as: .json).utf8)) as? [String: Any]
        let segments = json?["segments"] as? [[String: Any]]
        #expect(segments?.first?["speaker"] as? String == "Илья")
        #expect(segments?.last?["speakerID"] as? String == "others")
        #expect(json?["title"] as? String == "Планёрка")
    }

    @Test func listMetadataMigratesAndStaysInSync() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "soroka-calls-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = CallStore(directory: dir)
        // Files written before the index kept metadata.
        var old = transcript
        old.title = "Планёрка"
        try store.save(old)
        let newer = CallTranscript(startedAt: Date(timeIntervalSince1970: 100), duration: 5, app: "Telegram", language: .ru,
                                   engine: "test", segments: [TranscriptSegment(speaker: .remote(1), start: 0, end: 1, text: "Да.")])
        try store.save(newer)
        let index = try CallIndex(url: dir.appending(path: "index.sqlite"))
        let list = store.listMetadata(index: index)
        #expect(list.map(\.id) == [newer.id, old.id])
        #expect(list[1].displayTitle == "Планёрка" && list[1].speakers == [.me, .others] && list[1].segmentCount == 3)
        #expect(try index.metadata().count == 2)
        #expect(try index.search("дела").first?.callID == old.id) // turns of unindexed files are added too
        // Placeholders keep what list rows need, and are never written over the stored transcript.
        let placeholder = list[1].placeholder
        #expect(placeholder.isPlaceholder && placeholder.segments.isEmpty)
        #expect(placeholder.speakers == [.me, .others] && placeholder.displayTitle == "Планёрка")
        #expect(throws: CallStore.StoreError.self) { try store.save(placeholder) }
        #expect(CallMetadata(placeholder) == list[1])
        // Renamed in the app (store + index): the list picks it up; a deleted file drops its row.
        var renamed = try store.load(old.id)
        renamed.rename(.others, to: "Анна")
        try store.save(renamed)
        try index.index(renamed, fileDate: store.fileDate(renamed.id))
        try store.delete(newer.id)
        let after = store.listMetadata(index: index)
        #expect(after.map(\.id) == [old.id])
        #expect(after[0].name(of: .others) == "Анна")
        #expect(try index.metadata().count == 1)
        #expect(store.listMetadata(index: nil) == after)
    }

    /// Another process (Release / Dev / soroka-bench) holding the write lock briefly: indexing waits for it
    /// (`sqlite3_busy_timeout`) instead of failing with SQLITE_BUSY.
    @Test func indexWaitsForAnotherWriter() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "soroka-index-\(UUID().uuidString).sqlite")
        defer { for suffix in ["", "-wal", "-shm"] { try? FileManager.default.removeItem(atPath: url.path + suffix) } }
        let index = try CallIndex(url: url)
        var other: OpaquePointer?
        #expect(sqlite3_open(url.path, &other) == SQLITE_OK)
        defer { sqlite3_close(other) }
        #expect(sqlite3_exec(other, "BEGIN IMMEDIATE", nil, nil, nil) == SQLITE_OK)
        let holder = UnsafeSendable(other)
        let release = Thread {
            Thread.sleep(forTimeInterval: 0.3)
            sqlite3_exec(holder.value, "COMMIT", nil, nil, nil)
        }
        release.start()
        try index.index(transcript)
        #expect(try index.search("дела").count == 1)
    }

    @Test func indexUsesRenamedSpeakers() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "soroka-index-\(UUID().uuidString).sqlite")
        defer { try? FileManager.default.removeItem(at: url) }
        let index = try CallIndex(url: url)
        var t = transcript
        t.rename(.others, to: "Анна")
        try index.index(t)
        #expect(try index.search("дела").first?.speaker == "Анна")
        try index.remove(t.id)
        #expect(try index.search("дела").isEmpty)
    }
}

/// A non-Sendable value handed to another thread that the test sequences by hand.
private struct UnsafeSendable<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
