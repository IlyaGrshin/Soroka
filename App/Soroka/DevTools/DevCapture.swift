#if DEBUG
import AVFoundation
import Foundation
import Observation
import SorokaAudio
import SorokaCalls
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
    var callsDirectory: URL { root.appending(path: "calls", directoryHint: .isDirectory) }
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

    // MARK: - Captions / calls

    /// A captions or call session for the developer tools: metrics go to the journal (tools on), audio + captions
    /// to `dataset/calls/<date>/<id>/` (capture on). nil when the developer tools are off. Callable from any thread.
    ///
    ///     let dev = DevCapture.captionsSession(kind: "captions", language: "ru")
    ///     dev?.audio(chunk.samples, source: "remote")                       // 16 kHz mono, per source
    ///     dev?.caption(text, speaker: "S1", start: 12.3, end: 13.1)          // committed captions only
    ///     dev?.metric("live.hop_ms", ms)                                     // any latency, pooled in the journal
    ///     dev?.finish()
    nonisolated static func captionsSession(kind: String, language: String) -> DevCallCapture? {
        guard DevProbe.isEnabled else { return nil }
        let capture = UserDefaults.standard.bool(forKey: DevTools.Key.capture)
        let root = DevTools.root.appending(path: "dataset/calls", directoryHint: .isDirectory)
        return DevCallCapture(kind: kind, language: language, directory: capture ? root : nil)
    }
}

/// See `DevCapture.captionsSession`. Thread-safe; audio is written to disk as it arrives (no growing buffers).
final class DevCallCapture: Sendable {
    let id: String
    let kind: String
    let language: String
    let started = Date()
    private let directory: URL?
    private let queue = DispatchQueue(label: "soroka.dev.calls", qos: .utility)
    private let state = Mutex(State())

    private struct State {
        var writers: [String: StreamingWAV] = [:]
        var captions: [Caption] = []
        var captionCount = 0
        var speakers: Set<String> = []
        var samples: [String: [Double]] = [:]
        var labels: [String: String] = [:]
        var finished = false
    }

    struct Caption: Codable, Sendable {
        var text: String
        var speaker: String?
        var start: Double
        var end: Double
    }

    init(kind: String, language: String, directory: URL?) {
        let id = UUID().uuidString.prefix(8).lowercased()
        self.id = id
        self.kind = kind
        self.language = language
        self.directory = directory.map {
            $0.appending(path: DevCapture.dayDirectoryName(Date()), directoryHint: .isDirectory)
                .appending(path: id, directoryHint: .isDirectory)
        }
    }

    private var sessionDirectory: URL? { directory }

    /// Audio and caption text are saved (capture on); otherwise only metrics go to the journal.
    var capturesAudio: Bool { directory != nil }

    /// 16 kHz mono audio of one source ("mic", "remote", …). Ignored unless capture is on.
    func audio(_ samples: [Float], source: String) {
        guard let dir = sessionDirectory, !samples.isEmpty else { return }
        queue.async { [self] in
            state.withLock { s in
                guard !s.finished else { return }
                if s.writers[source] == nil { s.writers[source] = StreamingWAV(url: dir.appending(path: "\(source).wav")) }
                s.writers[source]?.append(samples)
            }
        }
    }

    /// A committed caption (text kept only when capture is on; the journal gets counts only).
    func caption(_ text: String, speaker: String?, start: Double, end: Double) {
        let keep = sessionDirectory != nil
        state.withLock { s in
            s.captionCount += 1
            if let speaker { s.speakers.insert(speaker) }
            if keep { s.captions.append(Caption(text: text, speaker: speaker, start: start, end: end)) }
        }
    }

    /// Any per-event value (ms), pooled into the journal's P50/P95.
    func metric(_ key: String, _ value: Double) {
        state.withLock { $0.samples[key, default: []].append(value) }
    }

    /// A short label of the session (language decided, route, …) — never text.
    func label(_ key: String, _ value: String) {
        state.withLock { $0.labels[key] = value }
    }

    /// Feeds `metric` / `label` from the captions, speaker and post-call code (`SorokaCalls.LiveProbe`).
    var probe: LiveProbe {
        LiveProbe(metric: { [self] in metric($0, $1) }, label: { [self] in label($0, $1) })
    }

    /// Passes `chunks` through, writing them to `<source>.wav` (capture on; otherwise `chunks` itself).
    func recording(_ chunks: AsyncStream<AudioChunk>, source: String) -> AsyncStream<AudioChunk> {
        guard capturesAudio else { return chunks }
        let (out, continuation) = AsyncStream<AudioChunk>.makeStream(bufferingPolicy: .unbounded)
        Task.detached(priority: .userInitiated) { [self] in
            for await chunk in chunks {
                audio(chunk.samples, source: source)
                continuation.yield(chunk)
            }
            continuation.finish()
        }
        return out
    }

    func finish() {
        let (captions, samples, labels, count, speakers, wasFinished) = state.withLock { s in
            defer { s.finished = true }
            return (s.captions, s.samples, s.labels, s.captionCount, s.speakers.count, s.finished)
        }
        guard !wasFinished else { return }
        let duration = Date().timeIntervalSince(started)
        var record = DevSessionRecord(kind: kind, date: started, labels: labels.merging(["lang": language]) { a, _ in a },
                                      samples: samples)
        record.metrics["duration_s"] = duration
        record.metrics["captions"] = Double(count)
        record.metrics["speakers"] = Double(speakers)
        Task { @MainActor in DevTools.shared.add(record) }
        guard let dir = sessionDirectory else { return }
        let id = id, language = language, kind = kind
        queue.async { [self] in
            let sources = state.withLock { s -> [String] in
                for writer in s.writers.values { writer.finish() }
                return s.writers.keys.sorted()
            }
            let encoder = DevDatasetItem.encoder
            let lines = captions.compactMap { try? encoder.encode($0) }.map { String(decoding: $0, as: UTF8.self) }
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? (lines.joined(separator: "\n") + "\n").write(to: dir.appending(path: "captions.jsonl"), atomically: true, encoding: .utf8)
            // One manifest line per source; the captions are the hypothesis (references: label by hand).
            let manifest = dir.deletingLastPathComponent().appending(path: "manifest.jsonl")
            let hyp = captions.map(\.text).joined(separator: " ")
            for source in sources {
                let entry: [String: Any] = ["id": "\(kind)-\(id)-\(source)",
                                            "audio": "\(dir.lastPathComponent)/\(source).wav", "lang": language,
                                            "hyp_text": hyp, "kind": kind, "source": source,
                                            "speakers": Array(Set(captions.compactMap(\.speaker))).sorted()]
                guard var line = try? JSONSerialization.data(withJSONObject: entry, options: [.sortedKeys, .withoutEscapingSlashes])
                else { continue }
                line.append(0x0A)
                if let handle = try? FileHandle(forWritingTo: manifest) {
                    _ = try? handle.seekToEnd()
                    try? handle.write(contentsOf: line)
                    try? handle.close()
                } else {
                    try? line.write(to: manifest)
                }
            }
        }
    }
}

/// 16-bit PCM WAV written incrementally; the header sizes are patched on `finish`.
final class StreamingWAV: @unchecked Sendable {
    private let handle: FileHandle?
    private var samples = 0

    init(url: URL) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: url.path, contents: WAVWriter.data([]))
        handle = try? FileHandle(forWritingTo: url)
        _ = try? handle?.seekToEnd()
    }

    func append(_ chunk: [Float]) {
        guard let handle else { return }
        // Reuse the encoder: header (44 bytes) + PCM.
        try? handle.write(contentsOf: WAVWriter.data(chunk).dropFirst(44))
        samples += chunk.count
    }

    func finish() {
        guard let handle else { return }
        let header = WAVWriter.data([]).prefix(44)
        var patched = Data(header)
        let bytes = UInt32(samples * 2)
        withUnsafeBytes(of: (36 + bytes).littleEndian) { patched.replaceSubrange(4..<8, with: $0) }
        withUnsafeBytes(of: bytes.littleEndian) { patched.replaceSubrange(40..<44, with: $0) }
        try? handle.seek(toOffset: 0)
        try? handle.write(contentsOf: patched)
        try? handle.close()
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
