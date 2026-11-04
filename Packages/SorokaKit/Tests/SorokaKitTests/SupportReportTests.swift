import Foundation
import OSLog
import Testing
@testable import SorokaMetrics

struct SupportReportTests {
    private typealias Line = SupportReport.LogLine

    private static func line(_ level: Line.Level, _ subsystem: String = SupportReport.subsystem, category: String = "dictation",
                             _ message: String = "phase → ready", at seconds: TimeInterval = 0) -> Line {
        Line(date: Date(timeIntervalSince1970: 1_800_000_000 + seconds), level: level, subsystem: subsystem,
             category: category, message: message)
    }

    @Test func keepsOwnLinesFromInfoAndOthersOnlyErrors() {
        #expect(!SupportReport.keeps(Self.line(.debug)))
        #expect(SupportReport.keeps(Self.line(.info)))
        #expect(SupportReport.keeps(Self.line(.error)))
        #expect(!SupportReport.keeps(Self.line(.notice, "com.apple.coreml")))
        #expect(SupportReport.keeps(Self.line(.error, "com.apple.coreml")))
        #expect(SupportReport.keeps(Self.line(.fault, "")))
    }

    @Test func trimmingKeepsTheNewestLines() {
        let lines = (0..<10).map { Self.line(.info, SupportReport.subsystem, "\($0)", at: Double($0)) } + [Self.line(.debug)]
        let (kept, dropped) = SupportReport.trimmed(lines, limit: 4)
        #expect(dropped == 6)
        #expect(kept.map(\.message) == ["6", "7", "8", "9"])
    }

    @Test func textHasSectionsMetricsAndLog() {
        let report = SupportReport(
            title: "Soroka 0.2.8 (120) support report",
            sections: [.init("Permissions", ["Microphone: granted"]), .init("Crash reports", [])],
            metrics: "| Metric |\n",
            log: [Self.line(.info), Self.line(.error, "com.apple.coreml", category: "", "E5RT failed")],
            logNote: "12 older lines dropped")
        let text = report.text()
        #expect(text.hasPrefix("# Soroka 0.2.8 (120) support report\n"))
        #expect(text.contains("## Permissions\nMicrophone: granted\n"))
        #expect(text.contains("## Crash reports\n—\n"))
        #expect(text.contains("## Metrics\n| Metric |\n"))
        #expect(text.contains("## Log (2 lines)\n12 older lines dropped\n"))
        #expect(text.contains(" info dictation: phase → ready\n"))
        #expect(text.contains(" error com.apple.coreml: E5RT failed\n"))
    }

    @Test func crashReportsAreTheProcessOwnNewestFirst() throws {
        let tmp = TemporaryDirectory("soroka-crashes")
        let fm = FileManager.default
        for (name, age) in [("Soroka-2026-11-01-100000.ips", 3.0), ("Soroka-2026-11-03-100000.ips", 1.0),
                            ("Soroka Dev-2026-11-02-100000.ips", 2.0), ("Soroka-old.diag", 0.0), ("Other-1.ips", 0.0)] {
            let url = tmp.appending(path: name)
            try Data().write(to: url)
            try fm.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -age * 86_400)], ofItemAtPath: url.path)
        }
        let names = SupportReport.crashReports(of: "Soroka", in: tmp.url).map { $0.prefix { $0 != " " } }
        #expect(names == ["Soroka-2026-11-03-100000.ips", "Soroka-2026-11-01-100000.ips"])
        #expect(SupportReport.crashReports(of: "Soroka", in: tmp.appending(path: "missing")).isEmpty)
    }

    /// logd takes 2–5 s to answer even for one process: off in the everyday run (`SOROKA_LOG_TESTS=1 swift test`).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["SOROKA_LOG_TESTS"] != nil))
    func readsThisProcessLog() throws {
        let launch = Date()
        Logger(subsystem: SupportReport.subsystem, category: "support-test").error("support report probe")
        let (lines, _) = try SupportReport.readLog(since: launch.addingTimeInterval(-1))
        #expect(lines.contains { $0.category == "support-test" && $0.message == "support report probe" && $0.level == .error })
    }
}
