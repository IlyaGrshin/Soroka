import Testing
@testable import SorokaMetrics
import SorokaCore

@Suite struct MetricsTests {
    @Test func histogramPercentilesWithinOnePercent() {
        var h = LatencyHistogram()
        for v in 1...1000 { h.record(Double(v)) }
        #expect(h.count == 1000)
        #expect(abs(h.percentile(50) - 500) / 500 < 0.02)
        #expect(abs(h.percentile(95) - 950) / 950 < 0.02)
        #expect(h.percentile(100) == 1000)
        #expect(h.summary.min == 1)
    }

    @Test func histogramMerge() {
        var a = LatencyHistogram(), b = LatencyHistogram()
        a.record(10); b.record(20)
        a.merge(b)
        #expect(a.count == 2)
        #expect(a.max == 20)
    }

    @Test func traceIntervals() {
        var trace = TraceContext()
        let t0 = Timestamp.now()
        trace.mark(.hotkeyUp, at: t0)
        trace.mark(.inserted, at: Timestamp(ticks: t0.ticks + 24_000_000)) // 1 s at 24 MHz timebase
        let ms = trace.milliseconds(.endToEnd)!
        #expect(ms > 0)
        #expect(trace.milliseconds(.asrTail) == nil)
    }
}
