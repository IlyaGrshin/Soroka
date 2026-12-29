#if DEBUG
import AVFoundation
import Foundation
import Observation
import SorokaAudio
import SorokaInput
import SorokaMetrics
import SorokaText
import Synchronization

/// One line of a developer dataset manifest (`dataset/dictation/<date>/manifest.jsonl`), soroka-bench format:
/// `id`, `audio` (relative to the manifest), `lang`, `ref_text`, plus what the app produced and how it was labelled.
struct DevDatasetItem: Codable, Identifiable, Hashable {
    var id: String
    var audio: String
    var lang: String
    /// The user's edit of the inserted text (or the inserted text left unchanged); nil = unlabeled.
    var refText: String?
    var hypText: String
    var insertedText: String
    /// The user changed the dictated text after insertion.
    var corrected: Bool?
    /// How the reference was obtained: "corrected" / "unchanged" / "unreadable" / "edited-outside" / "manual".
    var label: String
    /// Review in the developer window: "good" / "bad" / nil.
    var review: String?
    var durationS: Double
    var engine: String
    var date: Date

    enum CodingKeys: String, CodingKey {
        case id, audio, lang, refText = "ref_text", hypText = "hyp_text", insertedText = "inserted_text", corrected,
             label, review, durationS = "duration_s", engine, date
    }

    static let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        e.dateEncodingStrategy = .iso8601
        return e
    }()

    static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }()
}

/// Audio + text capture for the bench (Settings → Диагностика → «Сохранять звук и текст для бенча», off by default).
/// Dictation: 16 kHz WAV, recognized and inserted text; ~10 s after the insertion the field is read again through
/// Accessibility and the user's edits of the dictated span become the reference (`ref_text`).
@MainActor
final class DevCapture {
    let root: URL
    var dictationDirectory: URL { root.appending(path: "dictation", directoryHint: .isDirectory) }
    /// Edits are read back this long after the insertion (or earlier, when the next dictation starts).
    static let readbackDelay: Duration = .seconds(10)

    private let io = DispatchQueue(label: "soroka.dev.capture", qos: .utility)
    private var pending: [UUID: (task: Task<Void, Never>, run: @MainActor () -> Void)] = [:]

    init(root: URL) {
        self.root = root
    }

    nonisolated static func dayDirectoryName(_ date: Date) -> String {
        date.formatted(.iso8601.year().month().day().dateSeparator(.dash))
    }

    func saveDictation(id: String, date: Date, audio: [Float], recognized: String, inserted: String, language: String,
                       engine: String, fieldBefore: String?, fieldAfter: String?, field: FocusedField?) {
        let dir = dictationDirectory.appending(path: Self.dayDirectoryName(date), directoryHint: .isDirectory)
        let wav = "\(id).wav"
        io.async { try? WAVWriter.write(audio, to: dir.appending(path: wav)) }
        var item = DevDatasetItem(id: id, audio: wav, lang: language, refText: nil, hypText: recognized,
                                  insertedText: inserted, corrected: nil, label: "unreadable", review: nil,
                                  durationS: Double(audio.count) / 16_000, engine: engine, date: date)
        guard let fieldBefore, let fieldAfter, let field,
              let region = InsertionReadback.insertedRange(before: fieldBefore, after: fieldAfter) else {
            append(item, to: dir)
            return
        }
        let key = UUID()
        let run: @MainActor () -> Void = { [weak self] in
            guard let self, self.pending.removeValue(forKey: key) != nil else { return }
            switch field.value.map({ InsertionReadback.reference(after: fieldAfter, region: region, later: $0) }) ?? .unknown {
            case .unchanged(let text):
                item.refText = text
                item.corrected = false
                item.label = "unchanged"
            case .corrected(let text):
                item.refText = text
                item.corrected = true
                item.label = "corrected"
            case .unknown:
                item.label = "edited-outside"
            }
            self.append(item, to: dir)
        }
        let task = Task { @MainActor in
            try? await Task.sleep(for: Self.readbackDelay)
            if !Task.isCancelled { run() }
        }
        pending[key] = (task, run)
    }

    /// Reads every pending field now (a new dictation is about to change the field).
    func flushReadbacks() {
        for (_, entry) in pending {
            entry.task.cancel()
            entry.run()
        }
    }

    private func append(_ item: DevDatasetItem, to dir: URL) {
        guard var encoded = try? DevDatasetItem.encoder.encode(item) else { return }
        encoded.append(0x0A)
        let line = encoded
        let url = dir.appending(path: "manifest.jsonl")
        io.async {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            if let handle = try? FileHandle(forWritingTo: url) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: line)
            } else {
                try? line.write(to: url)
            }
        }
    }

    /// Waits for queued writes (the review list reloads after this).
    nonisolated func sync() async {
        await withCheckedContinuation { continuation in io.async { continuation.resume() } }
    }
}

/// Review list of captured dictations: listen, fix the reference, mark good/bad (rewrites that day's manifest).
@MainActor @Observable
final class DevDatasetStore {
    struct Entry: Identifiable, Hashable {
        var id: String { item.id }
        var item: DevDatasetItem
        var manifest: URL
        var audioURL: URL { manifest.deletingLastPathComponent().appending(path: item.audio) }
    }

    private(set) var entries: [Entry] = []
    private(set) var playing: String?
    private var player: AVAudioPlayer?
    let directory: URL

    init(directory: URL) {
        self.directory = directory
    }

    func reload() {
        var out: [Entry] = []
        let fm = FileManager.default
        for day in (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [] {
            let manifest = day.appending(path: "manifest.jsonl")
            guard let text = try? String(contentsOf: manifest, encoding: .utf8) else { continue }
            for line in text.split(whereSeparator: \.isNewline) {
                if let item = try? DevDatasetItem.decoder.decode(DevDatasetItem.self, from: Data(line.utf8)) {
                    out.append(Entry(item: item, manifest: manifest))
                }
            }
        }
        entries = out.sorted { $0.item.date > $1.item.date }
    }

    var counts: (total: Int, labeled: Int, corrected: Int, bad: Int) {
        (entries.count, entries.filter { $0.item.refText != nil }.count,
         entries.filter { $0.item.corrected == true }.count, entries.filter { $0.item.review == "bad" }.count)
    }

    func update(_ item: DevDatasetItem) {
        guard let index = entries.firstIndex(where: { $0.id == item.id }) else { return }
        entries[index].item = item
        let manifest = entries[index].manifest
        let lines = entries.filter { $0.manifest == manifest }.sorted { $0.item.date < $1.item.date }
            .compactMap { try? DevDatasetItem.encoder.encode($0.item) }.map { String(decoding: $0, as: UTF8.self) }
        try? (lines.joined(separator: "\n") + "\n").write(to: manifest, atomically: true, encoding: .utf8)
    }

    func togglePlay(_ entry: Entry) {
        if playing == entry.id {
            player?.stop()
            playing = nil
            return
        }
        player = try? AVAudioPlayer(contentsOf: entry.audioURL)
        player?.play()
        playing = player == nil ? nil : entry.id
    }
}
#endif
