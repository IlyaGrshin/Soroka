import Foundation
import Synchronization
import Testing
@testable import SorokaCalls
@testable import SorokaInference

@Suite struct ProgressEventsTests {
    @Test func modelLoadEventsReplayUnfinishedLoads() async {
        let url = URL(filePath: "/tmp/progress-test-\(UUID().uuidString).mlmodelc")
        let load = ModelLoadEvents.makeLoad(url: url, unit: "neuralEngine")
        ModelLoadEvents.emit(load, .started)
        ModelLoadEvents.emit(load, .cpuBridged)
        // A late subscriber sees the latest state of the unfinished load, then live events.
        var events = ModelLoadEvents.stream().makeAsyncIterator()
        var first: ModelLoadEvent.Kind?
        while first == nil, let event = await events.next() {
            if event.load == load { first = event.kind }
        }
        #expect(first == .cpuBridged)
        #expect(ModelLoadEvents.inProgress.contains { $0.load == load })
        ModelLoadEvents.emit(load, .ready(source: .jit, milliseconds: 1234))
        while let event = await events.next() {
            guard event.load == load else { continue }
            #expect(event.kind == .ready(source: .jit, milliseconds: 1234))
            break
        }
        #expect(!ModelLoadEvents.inProgress.contains { $0.load == load })
    }

    @Test func prewarmQueuesOnlyExistingFilesAndReportsFailure() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "prewarm-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let bogus = dir.appending(path: "bogus.mlmodelc")
        try FileManager.default.createDirectory(at: bogus, withIntermediateDirectories: true)
        let missing = dir.appending(path: "missing.mlmodelc")
        var events = ModelLoadEvents.stream().makeAsyncIterator()
        await ModelRuntime.prewarm([missing, bogus].map { ModelPrewarmRequest(url: $0, computeUnit: .cpu) }).value
        var kinds: [String] = []
        while let event = await events.next() {
            #expect(event.load.url != missing)
            guard event.load.url == bogus else { continue }
            switch event.kind {
            case .queued: kinds.append("queued")
            case .started: kinds.append("started")
            case .failed: kinds.append("failed")
            case .ready: kinds.append("ready")
            case .cpuBridged: kinds.append("bridged")
            }
            if event.isFinal { break }
        }
        #expect(kinds == ["queued", "started", "failed"])
    }

    @Test func finalPassReportsProgressToCompletion() async throws {
        let audio = [Float](repeating: 0.1, count: 10 * 16_000)
        let turns = [SpeakerTurn(start: 1, end: 2, speaker: 0), SpeakerTurn(start: 3, end: 5, speaker: 1),
                     SpeakerTurn(start: 6, end: 9, speaker: 0)]
        let recognizers = CallRecognizers(ru: nil, en: nil, fallback: LengthEngine())
        let seen = Mutex<[CallFinalPass.Progress]>([])
        var stats = CallFinalPass.Stats()
        _ = try await CallFinalPass.transcribeByTurns(audio, turns: turns, recognizers: recognizers, stats: &stats) { p in
            seen.withLock { $0.append(p) }
        }
        let reports = seen.withLock { $0 }
        #expect(reports.first?.turnsDone == 0)
        #expect(reports.last?.turnsDone == 3 && reports.last?.turnsTotal == 3)
        #expect(reports.last?.fraction == 1)
        #expect(zip(reports, reports.dropFirst()).allSatisfy { $0.fraction <= $1.fraction })
        #expect(abs((reports.last?.audioDone ?? 0) - (reports.last?.audioTotal ?? -1)) < 1e-9)
    }
}
