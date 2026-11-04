import Foundation
import OSLog

/// «Отчёт для поддержки» (Settings → Ещё): one text the user sends to the developer. Sections of facts the
/// app gathers (versions, Mac, permissions, models, settings), this launch's metrics table, the newest crash report
/// names and this process's log. Nothing leaves the Mac on its own: only when the user presses «Отправить».
///
/// The log is what `Logger` already writes, so the rule for it holds here too: no recognized or inserted text, no
/// keystrokes, no audio. Values not marked `.public` stay `<private>` in a Release build; other frameworks' messages
/// in our process (Core ML, audio, Sparkle) are kept only at error and fault level.
public struct SupportReport: Sendable, Equatable {
    public struct Section: Sendable, Equatable {
        public var title: String
        public var lines: [String]

        public init(_ title: String, _ lines: [String]) {
            self.title = title
            self.lines = lines
        }
    }

    public struct LogLine: Sendable, Equatable {
        public enum Level: Int, Sendable, Comparable {
            case debug, info, notice, error, fault

            public static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }

            var name: String {
                switch self {
                case .debug: "debug"
                case .info: "info"
                case .notice: "notice"
                case .error: "error"
                case .fault: "fault"
                }
            }
        }

        public var date: Date
        public var level: Level
        public var subsystem: String
        public var category: String
        public var message: String

        public init(date: Date, level: Level, subsystem: String, category: String, message: String) {
            self.date = date
            self.level = level
            self.subsystem = subsystem
            self.category = category
            self.message = message
        }
    }

    public static let subsystem = "com.grshn.soroka"
    /// The newest lines kept (a day of dictation writes a few hundred; a stuck loop can write many thousands).
    public static let maxLogLines = 5_000

    public var title: String
    public var sections: [Section]
    /// `PerfSnapshotExport.markdown()` of this launch.
    public var metrics: String
    public var log: [LogLine]
    /// Lines dropped from the start of the log (`maxLogLines`), or why it could not be read.
    public var logNote: String?

    public init(title: String, sections: [Section], metrics: String, log: [LogLine], logNote: String? = nil) {
        self.title = title
        self.sections = sections
        self.metrics = metrics
        self.log = log
        self.logNote = logNote
    }

    /// Our own lines from info up; other subsystems' only errors and faults.
    public static func keeps(_ line: LogLine) -> Bool {
        line.subsystem == subsystem ? line.level >= .info : line.level >= .error
    }

    /// The kept lines, the newest `limit` of them, and how many older ones were dropped.
    public static func trimmed(_ lines: some Sequence<LogLine>, limit: Int = maxLogLines) -> (lines: [LogLine], dropped: Int) {
        var kept = lines.filter(keeps)
        let dropped = max(0, kept.count - limit)
        if dropped > 0 { kept.removeFirst(dropped) }
        return (kept, dropped)
    }

    /// This process's log since `date` (its launch). Reading the current process needs no entitlement.
    public static func readLog(since date: Date) throws -> (lines: [LogLine], dropped: Int) {
        let store = try OSLogStore(scope: .currentProcessIdentifier)
        // Filtered in logd as well: other frameworks' info and debug lines are most of a process's log.
        let wanted = NSPredicate(format: "subsystem == %@ OR messageType >= 16", subsystem)
        let entries = try store.getEntries(at: store.position(date: date), matching: wanted)
        let lines = entries.lazy.compactMap { $0 as? OSLogEntryLog }.compactMap { entry -> LogLine? in
            let level: LogLine.Level? = switch entry.level {
            case .debug: .debug
            case .info: .info
            case .notice: .notice
            case .error: .error
            case .fault: .fault
            default: nil
            }
            guard let level else { return nil }
            return LogLine(date: entry.date, level: level, subsystem: entry.subsystem, category: entry.category,
                           message: entry.composedMessage)
        }
        return trimmed(lines)
    }

    /// Up to `limit` crash reports of `process` (`<process>-<date>.ips`), newest first: name and date only, the user
    /// attaches a file when asked.
    public static func crashReports(of process: String, in directory: URL, limit: Int = 5) -> [String] {
        let keys: [URLResourceKey] = [.contentModificationDateKey]
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys)) ?? []
        return files
            .filter { $0.pathExtension == "ips" && $0.lastPathComponent.hasPrefix("\(process)-") }
            .map { ($0.lastPathComponent, (try? $0.resourceValues(forKeys: Set(keys)))?.contentModificationDate ?? .distantPast) }
            .sorted { $0.1 > $1.1 }
            .prefix(limit)
            .map { "\($0.0) (\(Self.timestamp($0.1)))" }
    }

    public func text() -> String {
        var out = ["# \(title)", ""]
        for section in sections {
            out += ["## \(section.title)"] + (section.lines.isEmpty ? ["—"] : section.lines) + [""]
        }
        out += ["## Metrics", metrics.trimmingCharacters(in: .newlines), "", "## Log (\(log.count) lines)"]
        if let logNote { out.append(logNote) }
        out += log.map(Self.format)
        return out.joined(separator: "\n") + "\n"
    }

    /// `2026-11-04 15:30:01.123 error dictation: …`; another subsystem's name before the category.
    static func format(_ line: LogLine) -> String {
        let source = line.subsystem == subsystem ? line.category
            : [line.subsystem, line.category].filter { !$0.isEmpty }.joined(separator: " ")
        return "\(timestamp(line.date, fraction: true)) \(line.level.name) \(source): \(line.message)"
    }

    /// Local time, as the user remembers when it broke.
    public static func timestamp(_ date: Date, fraction: Bool = false) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = fraction ? "yyyy-MM-dd HH:mm:ss.SSS" : "yyyy-MM-dd HH:mm"
        return formatter.string(from: date)
    }
}
