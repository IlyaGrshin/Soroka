import Foundation
import Testing
import SorokaCore

@Suite struct SetupStatusTests {
    private let now = Date(timeIntervalSinceReferenceDate: 1_000_000)
    private let mb: Int64 = 1_000_000

    private func status() -> SetupStatus { SetupStatus(visibleAfter: 1) }

    @Test func warmLaunchStaysQuiet() {
        var status = status()
        let starting = SetupSnapshot(phase: .starting, startingSince: now.addingTimeInterval(-0.3), preparationEstimate: 40)
        #expect(status.reading(starting, at: now) == nil)
        #expect(status.reading(SetupSnapshot(dictationWorks: true), at: now) == nil)
    }

    @Test func slowWarmStartShowsPreparing() {
        var status = status()
        let starting = SetupSnapshot(phase: .starting, startingSince: now.addingTimeInterval(-5), preparationEstimate: 40)
        #expect(status.reading(starting, at: now)?.stage == .preparing)
    }

    @Test func downloadStagesFollowTheDownloader() {
        var status = status()
        let steps = [SetupSnapshot.Step(bytes: 100 * mb, state: .inFlight(receivedBytes: 50 * mb)),
                     SetupSnapshot.Step(bytes: 200 * mb, state: .untouched(installed: false))]
        var snapshot = SetupSnapshot(steps: steps, activity: .running, phase: .needsSetup, preparationEstimate: 40)
        let downloading = status.reading(snapshot, at: now)
        #expect(downloading?.stage == .downloading(current: 1, count: 2))
        #expect((downloading?.fraction ?? 0) > 0)
        #expect(downloading?.isWaiting == true)
        snapshot.activity = .paused
        #expect(status.reading(snapshot, at: now)?.stage == .paused(current: 1, count: 2))
        snapshot.activity = .failed("Нет сети")
        #expect(status.reading(snapshot, at: now)?.stage == .downloadFailed("Нет сети"))
        #expect(status.reading(snapshot, at: now)?.failed == true)
        snapshot.activity = .running
        snapshot.steps = [SetupSnapshot.Step(bytes: 100 * mb, state: .installed),
                          SetupSnapshot.Step(bytes: 200 * mb, state: .extracting),
                          SetupSnapshot.Step(bytes: 50 * mb, state: .untouched(installed: false))]
        #expect(status.reading(snapshot, at: now)?.stage == .unpacking(current: 2, count: 3))
    }

    @Test func afterTheDownloadTheRecognizerPrepares() {
        var status = status()
        let steps = [SetupSnapshot.Step(bytes: 100 * mb, state: .installed)]
        let needsSetup = SetupSnapshot(steps: steps, phase: .needsSetup, preparationEstimate: 40)
        #expect(status.reading(needsSetup, at: now)?.stage == .preparing) // starts within a second
        let starting = SetupSnapshot(steps: steps, phase: .starting, startingSince: now.addingTimeInterval(-10),
                                     preparationEstimate: 40)
        let preparing = status.reading(starting, at: now)
        #expect(preparing?.stage == .preparing)
        #expect(preparing?.overdue == false)
        let late = SetupSnapshot(steps: steps, phase: .starting, startingSince: now.addingTimeInterval(-400),
                                 preparationEstimate: 40)
        #expect(status.reading(late, at: now)?.overdue == true)
    }

    @Test func modelsInPlaceButAPermissionMissing() {
        var status = status()
        let steps = [SetupSnapshot.Step(bytes: 100 * mb, state: .installed)]
        let missing = SetupSnapshot(steps: steps, phase: .needsSetup, setupMissing: true, preparationEstimate: 40)
        let reading = status.reading(missing, at: now)
        #expect(reading?.stage == .waitingForSetup)
        #expect(reading?.isWaiting == false)
        #expect(reading?.fraction == 1)
        // Nothing downloaded in this run (a later launch): nothing to show.
        #expect(status.reading(SetupSnapshot(phase: .needsSetup, setupMissing: true), at: now) == nil)
    }

    @Test func readyAndFailed() {
        var status = status()
        let steps = [SetupSnapshot.Step(bytes: 100 * mb, state: .installed)]
        let ready = status.reading(SetupSnapshot(steps: steps, dictationWorks: true), at: now)
        #expect(ready?.stage == .ready)
        #expect(ready?.fraction == 1)
        let failed = status.reading(SetupSnapshot(steps: steps, phase: .failed("Нет модели")), at: now)
        #expect(failed?.stage == .dictationFailed("Нет модели"))
    }

    @Test func backgroundPreparationShowsOnlyOnceDictationWorks() {
        var status = status()
        let background = SetupReading.Background(remaining: 90, overdue: false, onlyDictation: true)
        #expect(status.reading(SetupSnapshot(dictationWorks: true, background: background), at: now)?.background == background)
        let starting = SetupSnapshot(phase: .starting, startingSince: now.addingTimeInterval(-5), background: background)
        #expect(status.reading(starting, at: now)?.background == nil)
    }

    @Test func barNeverGoesBackWithinOneWaitAndStartsOverForTheNext() {
        var status = status()
        let fast = [SetupSnapshot.Step(bytes: 100 * mb, state: .inFlight(receivedBytes: 80 * mb))]
        let slow = [SetupSnapshot.Step(bytes: 100 * mb, state: .inFlight(receivedBytes: 10 * mb))]
        let first = status.reading(SetupSnapshot(steps: fast, activity: .running, preparationEstimate: 40), at: now)?.fraction ?? 0
        let second = status.reading(SetupSnapshot(steps: slow, activity: .running, preparationEstimate: 40), at: now)?.fraction ?? 0
        #expect(second >= first)
        _ = status.reading(SetupSnapshot(steps: [SetupSnapshot.Step(bytes: 100 * mb, state: .installed)], dictationWorks: true),
                           at: now)
        let next = status.reading(SetupSnapshot(steps: slow, activity: .running, preparationEstimate: 40), at: now)?.fraction ?? 1
        #expect(next < first) // a new wait
    }
}
