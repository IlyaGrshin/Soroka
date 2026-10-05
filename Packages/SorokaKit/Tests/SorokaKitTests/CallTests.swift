import Foundation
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
        #expect(srt.hasPrefix("1\n00:00:00,000 --> 00:00:02,000\nЯ: Привет."))
        let vtt = try TranscriptExport.render(transcript, as: .vtt)
        #expect(vtt.contains("00:00:04.000 --> 00:00:06.000\n<v Собеседники>Как дела?"))
        #expect(try TranscriptExport.render(transcript, as: .markdown).contains("**Я** [00:00]: Привет. Начнём."))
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
        #expect(t.turns.map(\.speaker.label) == ["Собеседник 1", "Я", "Собеседник 2", "Собеседник 1"])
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
        #expect(hits.first?.speaker == "Я")
        #expect(try index.search("release").first?.start == 10)
        #expect(try index.search("несуществующее").isEmpty)
        try index.index(t) // re-indexing replaces rows
        #expect(try index.search("отчёт").count == 1)
        try index.removeAll()
        #expect(try index.search("отчёт").isEmpty)
        try? FileManager.default.removeItem(at: url)
    }
}
