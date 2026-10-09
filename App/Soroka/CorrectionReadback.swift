import Foundation
import SorokaInput
import SorokaMetrics
import SorokaText

/// The user's corrections of dictated text, for learning the vocabulary (Settings → Словарь → «Учиться на ваших
/// исправлениях»). The focused field is read through Accessibility at the dictation key press and after the last
/// insertion; at the next key press or `delay` later (whichever comes first, as in the developer capture) it is read
/// once more, and if the user changed words only inside the dictated span, `onCorrected(inserted, corrected)` gets
/// both versions of that span. Password fields, Soroka's own fields, fields longer than `maxFieldLength` and
/// dictations that went in through the pasteboard are skipped. Nothing is stored or logged here; the field text
/// lives in memory until the read-back.
@MainActor
final class CorrectionReadback {
    static let delay: Duration = .seconds(10)
    nonisolated static let maxFieldLength = 50_000
    /// Longer dictated spans are not compared.
    static let maxRegionLength = 2_000

    private struct Snapshot: Sendable {
        let field: FocusedField
        let value: String
    }

    var onCorrected: (_ inserted: String, _ corrected: String) -> Void = { _, _ in }

    /// The field at the key press (read off the main thread).
    private var before: Task<Snapshot?, Never>?
    /// The read-back waiting for the timeout or the next key press.
    private var pending: (task: Task<Void, Never>, run: () -> Void)?
    /// Bumped at every key press: a read-back scheduled for an older dictation is dropped.
    private var generation = 0

    /// Dictation key pressed (after the microphone started): reads the previous dictation's field now, then
    /// snapshots the focused field for this one.
    func began(_ inserter: TextInserter, enabled: Bool) {
        flush()
        generation += 1
        before = enabled ? Task.detached(priority: .utility) { Self.snapshot(inserter) } : nil
    }

    /// The last segment landed. `viaPasteboard`: some text went in with ⌘V (such fields often don't expose their text).
    func inserted(viaPasteboard: Bool) {
        guard let before, !viaPasteboard else {
            discard()
            return
        }
        self.before = nil
        let generation = generation
        Task { @MainActor [weak self] in
            guard let snapshot = await before.value else { return }
            let field = snapshot.field
            let after = await Task.detached(priority: .utility) { field.value }.value
            guard let self, self.generation == generation, let after, after.utf16.count <= Self.maxFieldLength,
                  let region = InsertionReadback.insertedRange(before: snapshot.value, after: after),
                  region.count <= Self.maxRegionLength else { return }
            self.schedule(field: field, after: after, region: region)
        }
    }

    /// The dictation failed or was cancelled.
    func discard() {
        before = nil
    }

    private func schedule(field: FocusedField, after: String, region: Range<Int>) {
        pending?.task.cancel()
        let run: () -> Void = { [weak self] in
            self?.pending = nil
            Task { @MainActor [weak self] in
                let later = await Task.detached(priority: .utility) { field.value }.value
                guard let self, let later else { return }
                switch InsertionReadback.reference(after: after, region: region, later: later) {
                case .corrected(let text):
                    PerfRecorder.shared.record("dictation.readback_corrected", 1)
                    self.onCorrected(InsertionReadback.text(after, region), text)
                case .unchanged:
                    PerfRecorder.shared.record("dictation.readback_corrected", 0)
                case .unknown:
                    break
                }
            }
        }
        let task = Task { @MainActor [weak self] in
            try? await Task.sleep(for: Self.delay)
            guard !Task.isCancelled, self?.pending != nil else { return }
            run()
        }
        pending = (task, run)
    }

    /// Reads the pending field now (the next dictation is about to change it).
    private func flush() {
        guard let pending else { return }
        pending.task.cancel()
        pending.run()
    }

    private nonisolated static func snapshot(_ inserter: TextInserter) -> Snapshot? {
        guard let field = inserter.focusedField(), !field.isSecure,
              field.pid != ProcessInfo.processInfo.processIdentifier,
              (field.characterCount ?? 0) <= maxFieldLength,
              let value = field.value, value.utf16.count <= maxFieldLength else { return nil }
        return Snapshot(field: field, value: value)
    }
}
