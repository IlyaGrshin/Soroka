import Foundation
import Testing
import SorokaMetrics

@Suite struct MetricCatalogTests {
    @Test func keySplitsOffTheEngineVariant() {
        let key = MetricKey("asr.decode_ms[gigaam_v3_e2e_rnnt@coreml:fp16_ane]")
        #expect(key.base == "asr.decode_ms")
        #expect(key.variant == "gigaam_v3_e2e_rnnt@coreml:fp16_ane")
        #expect(key.unit == .milliseconds)
        let plain = MetricKey("mic.cold_lost_ms")
        #expect(plain.base == "mic.cold_lost_ms" && plain.variant == nil)
    }

    @Test(arguments: [
        ("dictation.live_chunks", MetricUnit.count),
        ("dictation.live_divergences", .count),
        ("dictation.speculative_hit", .share),
        ("dictation.turn_commit", .share),
        ("model.cpu_bridge", .events),
        ("asr.rtfx[gigaam_v3_e2e_rnnt@coreml:fp16_ane]", .ratio),
        ("dictation.partial_ms", .milliseconds),
        ("live.lid_speech_s", .seconds),
        ("diarization.ms_per_audio_s", .count),
    ])
    func unitsAreNeverMillisecondsForCountsAndFlags(key: String, unit: MetricUnit) {
        #expect(MetricKey(key).unit == unit)
    }

    @Test func exportCarriesLabelsUnitsAndShares() throws {
        let recorder = PerfRecorder()
        for hit in [1.0, 1, 0, 1] { recorder.record("dictation.speculative_hit", hit) }
        for ms in [40.0, 60, 80] { recorder.record("asr.segment_ms[gigaam@ane]", ms) }
        recorder.record("model.cpu_bridge", 1)
        let env = PerfSnapshotExport.Environment(appVersion: "0.2.0", appBuild: "7", macOS: "Version 27.0 (Build 26A428)",
                                                 power: "ac", thermal: "nominal", launchedAt: Date(timeIntervalSince1970: 0),
                                                 capturedAt: Date(timeIntervalSince1970: 60))
        let export = PerfSnapshotExport(metrics: recorder.snapshot(), environment: env) { "L:" + $0.base }
        #expect(export.metrics.map(\.key) == ["asr.segment_ms[gigaam@ane]", "dictation.speculative_hit", "model.cpu_bridge"])
        let share = try #require(export.metrics.first { $0.key == "dictation.speculative_hit" })
        #expect(share.unit == .share && share.hits == 3 && share.n == 4)
        let segment = try #require(export.metrics.first)
        #expect(segment.label == "L:asr.segment_ms" && segment.variant == "gigaam@ane" && segment.n == 3)
        #expect(abs(segment.max - 80) < 1e-9)

        let decoded = try PerfSnapshotExport.decode(export.json())
        #expect(decoded == export)
        let markdown = export.markdown()
        #expect(markdown.contains("| L:dictation.speculative_hit |  | share | 4 | 3 / 4 (75 %) |"))
        #expect(markdown.contains("`asr.segment_ms[gigaam@ane]`"))
        #expect(markdown.contains("macOS Version 27.0 (Build 26A428)"))
    }
}
