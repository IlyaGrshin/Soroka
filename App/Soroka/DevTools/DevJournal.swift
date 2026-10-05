#if DEBUG
import AppKit
import Foundation
import SorokaMetrics
import UniformTypeIdentifiers

/// Metrics-only session journal: one JSON line per session in `journal/YYYY-MM-DD.jsonl` (never text or audio).
/// Lines are appended on a serial background queue. `Bench/scripts/journal_report.py` turns them into P50/P95
/// tables and compares two journals.
final class DevJournal: Sendable {
    let directory: URL
    private let queue = DispatchQueue(label: "soroka.dev.journal", qos: .utility)

    init(directory: URL) {
        self.directory = directory
    }

    static func fileName(for date: Date) -> String {
        DevCapture.dayDirectoryName(date) + ".jsonl"
    }

    func append(_ record: DevSessionRecord) {
        guard var line = try? DevSessionRecord.encoder().encode(record) else { return }
        line.append(0x0A)
        let url = directory.appending(path: Self.fileName(for: record.date))
        queue.async { appendLine(line, to: url) }
    }

    /// Records of the last `days` days, oldest first.
    func load(days: Int) -> [DevSessionRecord] {
        let decoder = DevSessionRecord.decoder()
        return (0..<days).reversed().flatMap { back -> [DevSessionRecord] in
            let date = Calendar.current.date(byAdding: .day, value: -back, to: Date())!
            guard let text = try? String(contentsOf: directory.appending(path: Self.fileName(for: date)), encoding: .utf8)
            else { return [] }
            return text.split(whereSeparator: \.isNewline).compactMap { try? decoder.decode(DevSessionRecord.self, from: Data($0.utf8)) }
        }
    }

    var files: [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "jsonl" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// Exports all journal days as one JSONL file chosen in a save panel.
    @MainActor func export() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "soroka-journal-\(Self.fileName(for: Date()))"
        panel.allowedContentTypes = [UTType(filenameExtension: "jsonl") ?? .json]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let files = files
        queue.async {
            var data = Data()
            for file in files { if let d = try? Data(contentsOf: file) { data.append(d) } }
            try? data.write(to: url, options: .atomic)
        }
    }
}

/// Appends `line` to the file at `url` (created, with its directory, if missing). Blocking: call on a background queue.
func appendLine(_ line: Data, to url: URL) {
    try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    if let handle = try? FileHandle(forWritingTo: url) {
        defer { try? handle.close() }
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: line)
    } else {
        try? line.write(to: url)
    }
}
#endif
