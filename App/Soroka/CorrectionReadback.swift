import AppKit
import Foundation
import Observation
import SorokaInput
import SorokaMetrics
import SorokaText

/// The user's corrections of dictated text, for learning the vocabulary (Settings → Словарь → «Учиться на ваших
/// исправлениях»).
///
/// 1. At the dictation key press the focused field is read through Accessibility (a window of its tail; Electron's
///    tree is switched on and the read retried once if the field isn't readable yet).
/// 2. After the last insertion it is read again (after ⌘V a few times, until the paste shows up); the dictated
///    region is the difference, kept with `InsertionReadback.contextLength` units of context on each side.
/// 3. The field is then polled every `pollInterval` (only around the region, plus the tail, so a long terminal
///    scrollback costs a short read) for up to `window`, and the region is found again by its context
///    (`InsertionReadback.find`), wherever it moved. The read-back concludes at the next dictation key press, when
///    focus leaves the field or app, when the field is gone, when the region is gone (a chat message sent, the
///    field cleared) or at the timeout. At a key press, focus change or timeout the reading of that moment counts;
///    otherwise the last reading seen twice in a row (so a word half retyped at the moment of sending never counts).
/// 4. If the region changed, `onCorrected(inserted, corrected)` gets both versions of it.
///
/// Why 60 s with polling rather than one read 10 s later: corrections happen when the user rereads the text, often
/// later than 10 s, and in chats and terminals the field is cleared or scrolled by Enter, so a single late read
/// mostly sees nothing; the poll keeps the last stable state before that.
///
/// Password fields and Soroka's own fields are skipped. Nothing is stored or logged here; the field text lives in
/// memory until the read-back concludes. `diagnostics` (Dev builds) keeps outcome codes only.
@MainActor
final class CorrectionReadback {
    static let window: Duration = .seconds(60)
    static let pollInterval: Duration = .milliseconds(500)
    /// Most UTF-16 units read at once (a window around the region, or the field's tail).
    nonisolated static let maxFieldLength = 50_000
    /// Longer dictated spans are not compared.
    nonisolated static let maxRegionLength = 2_000
    /// Text read before the region's last known start (edits above it shift it).
    nonisolated static let margin = 4_096

    private struct Snapshot: Sendable {
        let field: FocusedField
        let pid: pid_t
        /// Offset of `text` in the field (UTF-16).
        let start: Int
        let text: String
    }

    private enum SnapshotResult: Sendable {
        case ok(Snapshot)
        case failed(CorrectionDiagnostics.Result)
    }

    private enum Probe: Sendable {
        /// The field can't be read any more.
        case gone
        /// Read, but the region wasn't found.
        case missing(focused: Bool?)
        case located(InsertionReadback.Outcome, start: Int, focused: Bool?)
    }

    /// A dictation waiting for the user's corrections.
    private final class Pending {
        let field: FocusedField
        let pid: pid_t
        let anchored: InsertionReadback.Anchored
        let app: String?
        let viaPasteboard: Bool
        /// Last known offset of the region in the field.
        var start: Int
        var last: InsertionReadback.Outcome?
        /// The same reading twice in a row.
        var stable: InsertionReadback.Outcome?
        var misses = 0
        var task: Task<Void, Never>?

        init(field: FocusedField, pid: pid_t, anchored: InsertionReadback.Anchored, start: Int, app: String?, viaPasteboard: Bool) {
            self.field = field
            self.pid = pid
            self.anchored = anchored
            self.start = start
            self.app = app
            self.viaPasteboard = viaPasteboard
        }
    }

    var onCorrected: (_ inserted: String, _ corrected: String) -> Vocabulary.LearnResult = { _, _ in .disabled }
    /// Dev builds: the last outcomes (codes only).
    let diagnostics = CorrectionDiagnostics()

    /// The app's inserter (set at each key press): its focused field, for the focus check.
    private var inserter = TextInserter()
    /// The field at the key press (read off the main thread).
    private var before: Task<SnapshotResult, Never>?
    private var pending: Pending?
    /// Bumped at every key press: an insertion read-back for an older dictation is dropped.
    private var generation = 0

    /// Dictation key pressed (after the microphone started): concludes the previous dictation's read-back with the
    /// field as it is now, then snapshots the focused field for this one.
    func began(_ inserter: TextInserter, enabled: Bool) {
        flush()
        generation += 1
        self.inserter = inserter
        before = enabled ? Task.detached(priority: .utility) { await Self.snapshot(inserter) } : nil
    }

    /// The last segment landed. `viaPasteboard`: some text went in with ⌘V (the field may update a moment later).
    func inserted(viaPasteboard: Bool) {
        guard let before else { return }
        self.before = nil
        let generation = generation
        let app = NSWorkspace.shared.frontmostApplication?.localizedName
        Task { @MainActor [weak self] in
            let snapshot: Snapshot
            switch await before.value {
            case .ok(let value): snapshot = value
            case .failed(let reason):
                self?.diagnostics.record(reason, app: app, viaPasteboard: viaPasteboard)
                return
            }
            var failure: CorrectionDiagnostics.Result = viaPasteboard ? .pasteboardUnreadable : .insertionNotFound
            var found: (after: String, region: Range<Int>)?
            // ⌘V returns once the app has read the text; drawing it into the field can take a little longer.
            for delay in viaPasteboard ? [100, 250, 500, 1_000] : [0, 250] {
                if delay > 0 { try? await Task.sleep(for: .milliseconds(delay)) }
                guard self?.generation == generation else { return }
                let read = await Task.detached(priority: .utility) { Self.readAfter(snapshot) }.value
                if case .text(let start, let after) = read, start == snapshot.start,
                   let region = InsertionReadback.insertedRange(before: snapshot.text, after: after) {
                    found = (after, region)
                    break
                }
                if case .tooLong = read { failure = .tooLong }
            }
            guard let self, self.generation == generation else { return }
            guard let found else {
                diagnostics.record(failure, app: app, viaPasteboard: viaPasteboard)
                return
            }
            guard found.region.count <= Self.maxRegionLength else {
                diagnostics.record(.tooLong, app: app, viaPasteboard: viaPasteboard)
                return
            }
            watch(Pending(field: snapshot.field, pid: snapshot.pid,
                          anchored: InsertionReadback.Anchored(after: found.after, region: found.region),
                          start: snapshot.start + found.region.lowerBound, app: app, viaPasteboard: viaPasteboard))
        }
    }

    /// The dictation failed or was cancelled.
    func discard() {
        before = nil
    }

    // MARK: - Waiting for corrections

    private func watch(_ pending: Pending) {
        self.pending?.task?.cancel()
        self.pending = pending
        diagnostics.waiting = pending.app ?? "?"
        let deadline = ContinuousClock.now + Self.window
        pending.task = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: Self.pollInterval)
                guard !Task.isCancelled, let self, self.pending === pending else { return }
                let timedOut = ContinuousClock.now >= deadline
                let probe = await self.probe(pending)
                guard !Task.isCancelled, self.pending === pending else { return }
                if let concluded = Self.advance(pending, probe, frontmost: Self.frontmostPid, timedOut: timedOut) {
                    self.conclude(pending, concluded.outcome, trigger: concluded.trigger)
                    return
                }
            }
        }
    }

    /// One reading of a pending read-back: the trigger and the outcome to use if it concludes now.
    private static func advance(_ pending: Pending, _ probe: Probe, frontmost: pid_t?,
                                timedOut: Bool) -> (trigger: CorrectionDiagnostics.Trigger, outcome: InsertionReadback.Outcome?)? {
        func left(_ focused: Bool?) -> Bool { (frontmost != nil && frontmost != pending.pid) || focused == false }
        switch probe {
        case .gone:
            return (.fieldGone, pending.stable)
        case let .located(outcome, start, focused):
            pending.start = start
            if outcome == pending.last { pending.stable = outcome }
            pending.last = outcome
            pending.misses = 0
            if left(focused) { return (.focusChanged, outcome) }
            if timedOut { return (.timeout, outcome) }
        case .missing(let focused):
            pending.last = nil
            pending.misses += 1
            if left(focused) { return (.focusChanged, pending.stable) }
            if timedOut { return (.timeout, pending.stable) }
            if pending.misses >= 2 { return (.regionGone, pending.stable) }
        }
        return nil
    }

    /// Concludes the pending read-back with the field as it is now (the next dictation is about to change it).
    private func flush() {
        guard let pending else { return }
        self.pending = nil
        pending.task?.cancel()
        Task { @MainActor [weak self] in
            guard let self else { return }
            let outcome: InsertionReadback.Outcome? = switch await self.probe(pending) {
            case .located(let outcome, _, _): outcome
            case .gone, .missing: pending.stable
            }
            self.conclude(pending, outcome, trigger: .nextDictation)
        }
    }

    private func conclude(_ pending: Pending, _ outcome: InsertionReadback.Outcome?, trigger: CorrectionDiagnostics.Trigger) {
        if self.pending === pending { self.pending = nil }
        if self.pending == nil { diagnostics.waiting = nil }
        let result: CorrectionDiagnostics.Result
        switch outcome {
        case nil, .unknown?:
            result = .regionNotFound
        case .unchanged?:
            PerfRecorder.shared.record("dictation.readback_corrected", 0)
            result = .unchanged
        case .corrected(let text)?:
            PerfRecorder.shared.record("dictation.readback_corrected", 1)
            result = switch onCorrected(pending.anchored.dictated, text) {
            case .disabled: .disabled
            case .noCandidate: .correctedNoCandidate
            case .known: .known
            case .counted(let count): .candidateCounted(count)
            case .learned(let count): .learned(count)
            }
        }
        diagnostics.record(result, app: pending.app, viaPasteboard: pending.viaPasteboard, trigger: trigger)
    }

    // MARK: - Accessibility reads (off the main thread)

    private static var frontmostPid: pid_t? { NSWorkspace.shared.frontmostApplication?.processIdentifier }

    private func probe(_ pending: Pending) async -> Probe {
        let field = pending.field, anchored = pending.anchored, start = pending.start, inserter = inserter
        return await Task.detached(priority: .utility) { Self.probe(field, anchored, start: start, inserter: inserter) }.value
    }

    /// Reads around the region's last known place, then the tail (a terminal's scrollback moves it), and finds it.
    private nonisolated static func probe(_ field: FocusedField, _ anchored: InsertionReadback.Anchored, start: Int,
                                          inserter: TextInserter) -> Probe {
        guard let count = field.characterCount ?? field.value?.utf16.count else { return .gone }
        let around = max(0, start - margin)..<min(count, max(0, start - margin) + maxFieldLength)
        let tail = max(0, count - maxFieldLength)..<count
        var readable = false
        for window in around == tail ? [around] : [around, tail] {
            guard case .text(let offset, let text) = field.text(in: window, wholeValueLimit: maxFieldLength) else { continue }
            readable = true
            guard let range = InsertionReadback.find(anchored, in: text) else { continue }
            let found = InsertionReadback.text(text, range)
            let focused = inserter.focusedField().map { $0.isSame(as: field) }
            return .located(found == anchored.dictated ? .unchanged(found) : .corrected(found),
                            start: offset + range.lowerBound, focused: focused)
        }
        return readable ? .missing(focused: inserter.focusedField().map { $0.isSame(as: field) }) : .gone
    }

    private nonisolated static func snapshot(_ inserter: TextInserter) async -> SnapshotResult {
        let first = read(inserter)
        guard case .failed(.notReadable) = first else { return first }
        // Electron / Chromium: the tree may be off (the overlay turns it on in parallel); turn it on and retry once.
        _ = CaretLocator.shared.enableFrontmostApp()
        try? await Task.sleep(for: .milliseconds(250))
        return read(inserter)
    }

    private nonisolated static func read(_ inserter: TextInserter) -> SnapshotResult {
        guard let field = inserter.focusedField() else { return .failed(.notReadable) }
        if field.isSecure { return .failed(.secureField) }
        guard let pid = field.pid else { return .failed(.notReadable) }
        if pid == ProcessInfo.processInfo.processIdentifier { return .failed(.ownField) }
        let start = field.characterCount.map { max(0, $0 - maxFieldLength) } ?? 0
        switch field.text(in: start..<start + maxFieldLength, wholeValueLimit: maxFieldLength) {
        case let .text(offset, text): return .ok(Snapshot(field: field, pid: pid, start: offset, text: text))
        case .tooLong: return .failed(.tooLong)
        case .unreadable: return .failed(.notReadable)
        }
    }

    /// The field from the snapshot's start, long enough for the dictation.
    private nonisolated static func readAfter(_ snapshot: Snapshot) -> FocusedField.Read {
        let end = snapshot.start + snapshot.text.utf16.count + maxRegionLength + 1_024
        return snapshot.field.text(in: snapshot.start..<end, wholeValueLimit: maxFieldLength + maxRegionLength)
    }
}

/// Dev builds: the last read-back outcomes, in memory only and without any text (the app's name helps tell which
/// fields work), shown in Settings → Словарь. Release builds record nothing.
@MainActor @Observable
final class CorrectionDiagnostics {
    enum Trigger: String {
        case nextDictation, focusChanged, timeout, fieldGone, regionGone
    }

    enum Result: Equatable {
        /// No focused text field, or its text isn't exposed (even after turning Electron's tree on).
        case notReadable
        case secureField
        case ownField
        /// Longer than `CorrectionReadback.maxFieldLength` without `kAXStringForRange`, or a too long dictation.
        case tooLong
        /// Inserted with ⌘V, but the field never showed the text.
        case pasteboardUnreadable
        /// Inserted through Accessibility, but the field didn't change.
        case insertionNotFound
        /// Later readings never found the dictated region (or it was ambiguous).
        case regionNotFound
        case unchanged
        case correctedNoCandidate
        /// The pairs are already in the vocabulary or blocked.
        case known
        case candidateCounted(Int)
        case learned(Int)
        case disabled

        var code: String {
            switch self {
            case .notReadable: "notReadable"
            case .secureField: "secureField"
            case .ownField: "ownField"
            case .tooLong: "tooLong"
            case .pasteboardUnreadable: "pasteboardUnreadable"
            case .insertionNotFound: "insertionNotFound"
            case .regionNotFound: "regionNotFound"
            case .unchanged: "unchanged"
            case .correctedNoCandidate: "correctedNoCandidate"
            case .known: "known"
            case .candidateCounted(let count): "candidateCounted(\(count)/\(CorrectionMemory.confirmations))"
            case .learned(let count): "learned(\(count))"
            case .disabled: "disabled"
            }
        }
    }

    struct Entry: Identifiable {
        let id = UUID()
        let date: Date
        let app: String?
        let viaPasteboard: Bool?
        let trigger: Trigger?
        let result: Result
    }

    static let capacity = 20

    /// Newest first.
    private(set) var entries: [Entry] = []
    /// App of the read-back waiting for corrections, if any.
    var waiting: String?

    func record(_ result: Result, app: String?, viaPasteboard: Bool? = nil, trigger: Trigger? = nil) {
        #if DEBUG
        entries.insert(Entry(date: Date(), app: app, viaPasteboard: viaPasteboard, trigger: trigger, result: result), at: 0)
        if entries.count > Self.capacity { entries.removeLast(entries.count - Self.capacity) }
        #endif
    }
}
