import Foundation
import Testing
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaMetrics
@testable import SorokaPipelines
import SorokaText

@Suite(.serialized) struct DevToolsTests {
    private static func ticks(ms: Double, from base: UInt64) -> Timestamp {
        Timestamp(ticks: base + UInt64(ms * 1_000_000 / Timestamp.nanosPerTick))
    }

    #if DEBUG
    @Test func probeRecordsOnlyWhileEnabledAndActive() {
        DevProbe.setEnabled(false)
        DevProbe.beginSession()
        DevProbe.mark(.fnDown)
        #expect(DevProbe.endSession() == nil)

        DevProbe.setEnabled(true)
        defer { DevProbe.setEnabled(false) }
        DevProbe.beginSession()
        DevProbe.mark(.fnDown)
        DevProbe.audioArrived(endSample: 1_600)
        DevProbe.mark(.fnUp, a: 7)
        let log = DevProbe.endSession()
        #expect(log?.first(.fnUp)?.a == 7)
        #expect(log?.audioOrigin != nil)
        DevProbe.mark(.fnDown)  // after the session: ignored
        #expect(DevProbe.endSession() == nil)
    }

    /// Cost of one hook: off (atomic load) and on (lock + slot write). Printed for the report.
    @Test func probeOverhead() {
        let n = 200_000
        DevProbe.setEnabled(false)
        var start = Timestamp.now()
        for i in 0..<n { DevProbe.mark(.partialShown, a: i) }
        let offNs = start.milliseconds(to: .now()) * 1e6 / Double(n)
        DevProbe.setEnabled(true)
        defer { DevProbe.setEnabled(false) }
        var onNs = 0.0
        for _ in 0..<(n / DevProbe.capacity) {
            DevProbe.beginSession()
            start = Timestamp.now()
            for i in 0..<DevProbe.capacity { DevProbe.mark(.partialShown, a: i) }
            onNs += start.milliseconds(to: .now()) * 1e6
            _ = DevProbe.endSession()
        }
        onNs /= Double(n / DevProbe.capacity * DevProbe.capacity)
        print("DevProbe.mark: off \(String(format: "%.1f", offNs)) ns, on \(String(format: "%.1f", onNs)) ns")
        #expect(offNs < 1_000)  // -Onone: ~80 ns (one atomic load + call overhead)
        #expect(onNs < 5_000)
    }

    @Test func probeDropsWhenFull() {
        DevProbe.setEnabled(true)
        defer { DevProbe.setEnabled(false) }
        DevProbe.beginSession()
        for _ in 0..<(DevProbe.capacity + 5) { DevProbe.mark(.partialShown) }
        let log = DevProbe.endSession()
        #expect(log?.events.count == DevProbe.capacity)
        #expect((log?.dropped ?? 0) >= 5)
    }

    /// Real pipeline (fake engine, 20× replay): the session log turns into a waterfall with every stage.
    @Test func pipelineSessionProducesWaterfall() async throws {
        DevProbe.setEnabled(true)
        defer { DevProbe.setEnabled(false) }
        let audio = PipelineTests.audio()
        var options = DictationOptions()
        options.minSegment = 0.5
        let pipeline = DictationPipeline(engine: FakeEngine(), source: FileAudioSource(samples: audio, speed: 20),
                                         options: options)
        DevProbe.beginSession()
        DevProbe.mark(.fnDown)
        let stream = try await pipeline.begin(trace: TraceContext())
        let consumer = Task {
            var timeline = DictationWordTimeline()
            for await event in stream {
                timeline.apply(event)
                if case .segment(let s) = event {
                    DevProbe.mark(.insertStart, a: s.index)
                    DevProbe.mark(.insertEnd, a: s.index)
                    timeline.inserted(segment: s.index)
                }
            }
            return timeline
        }
        try await Task.sleep(for: .seconds(Double(audio.count) / 16_000 / 20 + 0.5))
        DevProbe.mark(.fnUp)
        _ = try await pipeline.end(trace: TraceContext())
        _ = await consumer.value
        let log = try #require(DevProbe.endSession())
        #expect(await pipeline.recordedAudio().count >= audio.count - 1_000)
        let record = DictationWaterfall.build(log)
        #expect(log.audioOrigin != nil)
        #expect((record.metrics["segments"] ?? 0) >= 3)  // ≥: other suites may run a pipeline meanwhile
        #expect((record.samples["cut_to_text_ms"]?.count ?? 0) >= 3)
        #expect((record.samples["insert_ms"]?.count ?? 0) >= 3)
        #expect(record.spans.contains { $0.lane == DictationWaterfall.Lane.speech })
        #expect(log.all(.asrStart).count >= 3)
        print("pipeline session: \(log.events.count) events, \(record.spans.count) spans")
    }
    #endif

    @Test func waterfallFromSyntheticSession() {
        let base = mach_continuous_time()
        func t(_ ms: Double) -> Timestamp { Self.ticks(ms: ms, from: base) }
        var events: [DevEvent] = []
        func add(_ kind: DevEventKind, _ ms: Double, ticks2: UInt64 = 0, a: Int32 = 0, b: Int32 = 0, c: Int32 = 0,
                 value: Double = 0, value2: Double = 0) {
            events.append(DevEvent(kind: kind, ticks: t(ms).ticks, ticks2: ticks2, a: a, b: b, c: c, value: value, value2: value2))
        }
        add(.fnDown, 0)
        add(.micStartBegin, 1); add(.micStartEnd, 30); add(.firstIOBuffer, 45); add(.firstChunk, 52)
        add(.speechStart, 300, a: 4_000)
        add(.partialShown, 700, a: 1, b: 1, c: 10); add(.partialShown, 1_020, a: 2, b: 0, c: 14)
        add(.speechEnd, 1_500, a: 22_000)
        add(.asrStart, 1_600, a: 1, b: 0, c: 20_000)
        add(.segmentCut, 1_600, ticks2: t(1_250).ticks, a: 0, b: 1, value: 0, value2: 20_000)
        add(.asrCompute, 1_620, a: 1, value: 12, value2: 3)
        add(.asrEnd, 1_620, a: 1)
        add(.insertStart, 1_625, a: 0); add(.insertEnd, 1_640, a: 0, b: 0)
        add(.fnUp, 2_000); add(.captureStopped, 2_010, a: 31_000); add(.postProcessed, 2_020)
        let log = DevEventLog(events: events, audioOrigin: t(50), dropped: 0)
        let record = DictationWaterfall.build(log, words: ([80, 120], [300]))
        #expect(record.metrics["mic_engine_start_ms"].map { abs($0 - 29) < 0.01 } == true)
        #expect(record.metrics["fn_down_to_first_sample_ms"].map { abs($0 - 45) < 0.01 } == true)
        #expect(record.samples["speech_end_to_cut_ms"]?.first.map { abs($0 - 350) < 0.01 } == true)
        #expect(record.samples["cut_to_text_ms"]?.first.map { abs($0 - 20) < 0.01 } == true)
        #expect(record.samples["insert_ms"]?.first.map { abs($0 - 15) < 0.01 } == true)
        #expect(record.metrics["fn_up_to_last_insert_ms"] == 0)
        #expect(record.metrics["partials"] == 2)
        #expect(record.samples["asr_encoder_ms"] == [12])
        // Speech in audio time: origin 50 ms + 4000 samples (250 ms) = 300 ms.
        let speech = record.spans.first { $0.lane == DictationWaterfall.Lane.speech }
        #expect(speech.map { abs($0.start - 300) < 0.01 && abs($0.end - 1_425) < 0.01 } == true)
        #expect(record.samples["word_visible_ms"] == [80, 120])
        // Journal line round-trips and carries no text.
        let data = try! DevSessionRecord.encoder().encode(record)
        let back = try! DevSessionRecord.decoder().decode(DevSessionRecord.self, from: data)
        #expect(back.spans.count == record.spans.count)
        let rows = DevStats.summary([record, back])
        #expect(rows.first { $0.key == "word_visible_ms" }?.count == 4)
    }

    @Test func wordTimelineLatencies() {
        let base = mach_continuous_time()
        func t(_ ms: Double) -> Timestamp { Self.ticks(ms: ms, from: base) }
        var timeline = DictationWordTimeline()
        timeline.apply(.partial(DictationPartial(stable: "", volatile: "привет")), at: t(500))
        timeline.apply(.partial(DictationPartial(stable: "привет", volatile: "мирр")), at: t(800))
        timeline.apply(.partial(DictationPartial()), at: t(1_000))
        timeline.apply(.segment(DictationSegment(index: 0, text: "Привет, мир.", cutAt: t(1_000), speechEndedAt: t(900),
                                                 range: 0..<16_000, atRelease: false, turnCommit: false)), at: t(1_020))
        timeline.inserted(segment: 0, at: t(1_040))
        let (visible, inserted) = timeline.latencies(alignment: [("привет", 0.4), ("мир", 0.9)], origin: t(0))
        #expect(visible.count == 2)
        #expect(abs(visible[0] - 100) < 0.01)  // shown at 500, spoken until 400
        #expect(abs(visible[1] - 120) < 0.01)  // "мирр" was wrong; right spelling at 1020
        #expect(inserted.map { $0.rounded() } == [640, 140])
    }

    @Test func readbackFindsInsertionAndCorrections() {
        let before = "Здравствуйте. "
        let after = "Здравствуйте. Пришлите отчёт завтра."
        let region = InsertionReadback.insertedRange(before: before, after: after)!
        #expect(InsertionReadback.text(after, region) == "Пришлите отчёт завтра.")
        #expect(InsertionReadback.reference(after: after, region: region, later: after) == .unchanged("Пришлите отчёт завтра."))
        #expect(InsertionReadback.reference(after: after, region: region, later: "Здравствуйте. Пришлите отчёт в среду.")
                == .corrected("Пришлите отчёт в среду."))
        #expect(InsertionReadback.reference(after: after, region: region, later: after + " Спасибо!")
                == .unchanged("Пришлите отчёт завтра."))
        #expect(InsertionReadback.reference(after: after, region: region, later: "Добрый день. Пришлите отчёт в среду.")
                == .unknown)
        #expect(InsertionReadback.reference(after: "a мир", region: 2..<5, later: "a миры") == .unknown)
    }

    @Test func wavRoundTrip() throws {
        let samples = (0..<16_000).map { Float(sin(Double($0) * 0.05)) * 0.5 }
        let url = FileManager.default.temporaryDirectory.appending(path: "soroka-wav-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try WAVWriter.write(samples, to: url)
        let loaded = try AudioFileLoader.load(url)
        #expect(loaded.count == samples.count)
        #expect(zip(loaded, samples).map { abs($0 - $1) }.max()! < 1e-3)
    }

    @Test func processSampleAndLoad() {
        let a = ProcessSampler.sample()
        var x = 0.0
        for i in 0..<2_000_000 { x += sqrt(Double(i)) }
        let b = ProcessSampler.sample()
        let load = ProcessSampler.delta(from: a, to: b)
        #expect(x > 0)
        #expect(b.threadCount > 0)
        #expect(b.residentBytes > 0)
        #expect(load.cpuPercent > 0)
        #expect(load.cpuPercentByGroup.keys.contains("главный поток") || !load.cpuPercentByGroup.isEmpty)
        let start = Timestamp.now()
        for _ in 0..<50 { _ = ProcessSampler.sample() }
        print("ProcessSampler.sample: \(String(format: "%.0f", start.milliseconds(to: .now()) * 1000 / 50)) µs, \(b.threadCount) threads")
    }
}
