import Testing
@testable import SorokaCore
@testable import SorokaRouter

/// The first-run wait as one bar: downloads, then the dictation recognizer (`SetupWait`, `SetupMeter`).
@Suite struct SetupProgressTests {
    static let total: Int64 = 900_000_000 // core 102 MB + ru 176 MB + en 621 MB

    @Test func etaIsDownloadPlusPreparationFromTheStart() {
        // Measured 22.5 MB/s: 40 s of download + 8 s until dictation works.
        let measured = SetupWait(downloadTotalBytes: Self.total, bytesPerSecond: 22_500_000, preparationEstimate: 8)
        #expect(abs(measured.remaining - 48) < 1e-9)
        #expect(measured.fraction == 0)
        // Before the first measurement the seed throughput gives an ETA at once.
        let seeded = SetupWait(downloadTotalBytes: Self.total, preparationEstimate: 8)
        #expect(seeded.rate == SetupWait.seedBytesPerSecond)
        #expect(abs(seeded.remaining - (Double(Self.total) / SetupWait.seedBytesPerSecond + 8)) < 1e-9)
        // Half downloaded, preparation not started.
        let half = SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: Self.total / 2, bytesPerSecond: 22_500_000,
                             preparationEstimate: 8)
        #expect(abs(half.remaining - 28) < 1e-9)
    }

    @Test func stagesAreWeightedByTheirEstimatedSeconds() {
        // Download done (40 s of 48), preparation not started: 40 / 48 of the bar.
        let downloaded = SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: Self.total, bytesPerSecond: 22_500_000,
                                   preparationEstimate: 8)
        #expect(abs(downloaded.fraction - 40.0 / 48) < 1e-9)
        #expect(abs(downloaded.downloadSeconds - 40) < 1e-9)
        #expect(downloaded.preparationSeconds == 8)
        // 4 s into preparation: (40 + 4) / 48.
        var preparing = downloaded
        preparing.preparationElapsed = 4
        #expect(abs(preparing.fraction - 44.0 / 48) < 1e-9)
        #expect(abs(preparing.remaining - 4) < 1e-9)
        // A slow preparation (nothing to download, e.g. after an OS update) is the whole bar.
        let onlyPreparation = SetupWait(preparationEstimate: 70, preparationElapsed: 35)
        #expect(abs(onlyPreparation.fraction - 0.5) < 1e-9)
    }

    @Test func runningStageStaysBelowItsEndAndOverdueIsHonest() {
        var wait = SetupWait(preparationEstimate: 8, preparationElapsed: 30)
        #expect(wait.overdue)
        #expect(wait.remaining == 0)
        #expect(wait.fraction == SetupWait.runningCap)
        #expect(wait.fraction < 1)
        wait.dictationReady = true
        #expect(!wait.overdue)
        #expect(wait.fraction == 1)
        #expect(wait.isFinished)
        // Downloading is never "overdue": its ETA follows the measured rate.
        let slow = SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: 1, bytesPerSecond: 2, preparationEstimate: 8,
                             preparationElapsed: 100)
        #expect(!slow.overdue)
    }

    @Test func dictationReadyDuringDownloadsLeavesOnlyTheDownload() {
        // Russian installed first: dictation works while English still downloads.
        let wait = SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: Self.total / 3, bytesPerSecond: 20_000_000,
                             preparationEstimate: 8, dictationReady: true)
        #expect(abs(wait.remaining - wait.downloadRemaining) < 1e-9)
        #expect(!wait.isFinished)
        #expect(wait.fraction < 1)
    }

    @Test func meterNeverMovesBackwards() {
        var meter = SetupMeter()
        var shown: [Double] = []
        // Slow start, then the measured rate quadruples (the download's weight shrinks: raw fraction drops).
        for (done, rate) in [(0.0, 5e6), (0.25, 5e6), (0.5, 5e6), (0.55, 20e6), (0.8, 20e6), (1.0, 20e6)] {
            shown.append(meter.show(SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: Int64(Double(Self.total) * done),
                                              bytesPerSecond: rate, preparationEstimate: 8)))
        }
        let raw = SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: Self.total / 100 * 55, bytesPerSecond: 20e6,
                            preparationEstimate: 8).fraction
        #expect(raw < shown[2], "the rate change alone would move the bar back")
        // Preparation starts, the engine restarts (its clock resets to 0), then dictation works.
        for (elapsed, ready) in [(Double?.some(3), false), (6, false), (0, false), (2, false), (nil, true)] {
            shown.append(meter.show(SetupWait(downloadTotalBytes: Self.total, downloadDoneBytes: Self.total, bytesPerSecond: 20e6,
                                              preparationEstimate: 8, preparationElapsed: elapsed, dictationReady: ready)))
        }
        #expect(zip(shown, shown.dropFirst()).allSatisfy { $0 <= $1 })
        #expect(shown.last == 1)
        meter.reset()
        #expect(meter.show(SetupWait(preparationEstimate: 8)) == 0)
    }

    @Test func inputsAreClamped() {
        let wait = SetupWait(downloadTotalBytes: -5, downloadDoneBytes: 10, bytesPerSecond: -1, preparationEstimate: -3,
                             preparationElapsed: -2)
        #expect(wait.downloadTotalBytes == 0)
        #expect(wait.downloadDoneBytes == 0)
        #expect(wait.remaining == 0)
        #expect((0...1).contains(wait.fraction))
    }
}

@Suite struct PreparationOrderTests {
    @Test func dictationFirstThenEndOfPhraseThenOtherLanguageThenSpeakers() {
        let items = PreparationOrder.items(dictation: .ru, languages: [.ru, .en], turnDetection: true)
        #expect(items == [.init(.dictation, .ru), .init(.endOfTurn), .init(.captions, .en), .init(.speakersLive)])
        #expect(PreparationOrder.background(dictation: .ru, languages: [.ru, .en], turnDetection: true) == Array(items.dropFirst()))
    }

    @Test func smartTurnOffAndOneLanguage() {
        #expect(PreparationOrder.items(dictation: .ru, languages: [.ru], turnDetection: false)
            == [.init(.dictation, .ru), .init(.speakersLive)])
        // English only: English dictation, no other recognizer.
        #expect(PreparationOrder.items(dictation: .en, languages: [.en], turnDetection: false)
            == [.init(.dictation, .en), .init(.speakersLive)])
        #expect(PreparationOrder.background(dictation: .en, languages: [.en, .ru], turnDetection: false)
            == [.init(.captions, .ru), .init(.speakersLive)])
    }
}
