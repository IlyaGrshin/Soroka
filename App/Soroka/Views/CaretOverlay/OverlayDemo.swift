import AppKit
import SorokaInput
import SwiftUI

/// Try the caret overlay without dictation:
///
///     defaults write com.grshn.soroka overlayDemo -bool YES      # then relaunch Soroka; hold Fn in any text field
///     defaults write com.grshn.soroka overlayDemoInsert -bool YES  # also insert the scripted text into the field
///
/// While Fn is held a scripted Russian sentence plays into the overlay word by word (partials, revisions, a
/// committed segment); on release it collapses into the caret. `play()` runs one session without Fn (menu item).
/// Uses its own listen-only Fn tap, independent of `AppModel`'s.
@MainActor
final class OverlayDemo {
    static private(set) var shared: OverlayDemo?

    /// Starts listening for Fn if the `overlayDemo` default is set. Call once at launch.
    static func startIfEnabled() {
        guard shared == nil, UserDefaults.standard.bool(forKey: "overlayDemo") else { return }
        let demo = OverlayDemo()
        shared = demo
        demo.listen()
    }

    let overlay = CaretOverlay()
    private let monitor = FnKeyMonitor()
    private let inserter = TextInserter()
    private var script: Task<Void, Never>?
    /// Text already "inserted" in this session (for the optional real insertion on release).
    private var pending = ""

    private var insertsText: Bool { UserDefaults.standard.bool(forKey: "overlayDemoInsert") }

    private func listen() {
        do { try monitor.start() } catch { return }
        Task { [weak self] in
            guard let events = self?.monitor.events else { return }
            for await event in events {
                self?.handle(event)
            }
        }
    }

    private func handle(_ event: HotkeyEvent) {
        switch event {
        case .pressed:
            startSession()
        case .released:
            script?.cancel()
            let rest = pending
            pending = ""
            Task { await overlay.finish { await self.insert(rest) } }
        case .cancelled:
            script?.cancel()
            pending = ""
            overlay.cancel()
        }
    }

    /// One scripted session without Fn: plays the whole script, then finishes.
    func play() {
        startSession()
        let current = script
        Task {
            await current?.value
            guard !(current?.isCancelled ?? true) else { return }
            let rest = pending
            pending = ""
            await overlay.finish { await self.insert(rest) }
        }
    }

    private func startSession() {
        script?.cancel()
        pending = ""
        overlay.begin()
        script = Task { [weak self] in
            await DemoScript.play { text, final in
                guard let self else { return }
                if final {
                    self.overlay.update(text: text, final: true)
                    await self.insert(text + " ")
                } else {
                    self.overlay.update(text: text, final: false)
                    self.pending = text
                }
            }
        }
    }

    private func insert(_ text: String) async {
        pending = ""
        guard insertsText, !text.isEmpty else {
            try? await Task.sleep(for: .milliseconds(120)) // stand-in for the insertion's latency
            return
        }
        _ = await inserter.insert(text)
    }
}

/// The scripted dictation: partial hypotheses growing word by word (with one revision, like a real recognizer),
/// then each sentence committed as a segment.
enum DemoScript {
    static let sentences: [(words: [String], revision: (index: Int, from: String)?)] = [
        ("Привет! Это Сорока — диктовка прямо у курсора.".split(separator: " ").map(String.init), (2, "Сорок")),
        ("Слова появляются по одному и плавно перетекают в поле, когда фраза готова.".split(separator: " ").map(String.init), nil),
        ("Отпустите клавишу — и всё соберётся обратно в курсор.".split(separator: " ").map(String.init), nil),
    ]

    /// Calls `emit(text, final)`; returns early when the task is cancelled.
    @MainActor
    static func play(_ emit: @MainActor (String, Bool) async -> Void) async {
        let pace: [UInt64] = [210, 170, 260, 190, 230, 160, 280, 200]
        for sentence in sentences {
            var shown: [String] = []
            for (i, word) in sentence.words.enumerated() {
                // A recognizer's first guess for a word is sometimes wrong, then fixed by the next partial.
                if let revision = sentence.revision, revision.index == i {
                    await emit((shown + [revision.from]).joined(separator: " "), false)
                    guard await pause(pace[i % pace.count]) else { return }
                }
                shown.append(word)
                await emit(shown.joined(separator: " "), false)
                guard await pause(pace[(i + 3) % pace.count]) else { return }
            }
            guard await pause(380) else { return }
            await emit(shown.joined(separator: " "), true)
            guard await pause(650) else { return }
        }
    }

    private static func pause(_ ms: UInt64) async -> Bool {
        try? await Task.sleep(for: .milliseconds(ms))
        return !Task.isCancelled
    }
}

// MARK: - Preview

/// Loops the demo script on a fake caret inside the preview canvas (no panel, no Accessibility).
private struct CaretOverlayPreview: NSViewRepresentable {
    func makeNSView(context: Context) -> CaretOverlayView {
        let view = CaretOverlayView(frame: CGRect(x: 0, y: 0, width: 620, height: 240))
        let caret = CGRect(x: 60, y: 70, width: 0, height: 18)
        Task { @MainActor in
            while !Task.isCancelled {
                view.show(caret: caret, lineHeight: caret.height)
                try? await Task.sleep(for: .milliseconds(600))
                await DemoScript.play { text, final in
                    if final {
                        view.setText(text)
                        try? await Task.sleep(for: .milliseconds(140))
                        view.commit()
                    } else {
                        view.setText(text)
                    }
                }
                await withCheckedContinuation { done in view.hide { done.resume() } }
                try? await Task.sleep(for: .seconds(1))
            }
        }
        return view
    }

    func updateNSView(_ nsView: CaretOverlayView, context: Context) {}
}

#Preview("Caret overlay") {
    CaretOverlayPreview()
        .frame(width: 620, height: 240)
        .background(Color(nsColor: .textBackgroundColor))
}
