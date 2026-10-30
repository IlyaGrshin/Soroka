#if DEBUG
import AppKit
import SorokaInput
import SwiftUI

/// Soroka Dev: try the caret overlay without dictation:
///
///     defaults write com.grshn.soroka.dev overlayDemo -bool YES      # then relaunch; hold Fn in any text field
///     defaults write com.grshn.soroka.dev overlayDemoInsert -bool YES  # also insert the scripted text into the field
///
/// While Fn is held a scripted Russian sentence plays into the overlay word by word (partials, revisions, a
/// committed segment); on release it collapses into the caret. Uses its own listen-only Fn tap, independent of
/// `AppModel`'s.
@MainActor
final class OverlayDemo {
    static private(set) var shared: OverlayDemo?

    /// Starts listening for Fn if the `overlayDemo` default is set. Call once at launch.
    static func startIfEnabled() {
        guard shared == nil, UserDefaults.standard.bool(forKey: SettingsKey.overlayDemo) else { return }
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

    private var insertsText: Bool { UserDefaults.standard.bool(forKey: SettingsKey.overlayDemoInsert) }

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
        case .escape:
            break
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

// MARK: - Demo window

/// Soroka Dev → «Демо диктовки» (developer settings → Диктовка, or `-debugOpenOverlayDemo 1`): the full script
/// dictated into a mock document, on light and dark documents. Onboarding's first page plays its first sentence.
struct OverlayDemoView: View {
    @State private var dark = false
    @State private var run = 0

    var body: some View {
        let layout = DemoStage.Layout.window
        VStack(spacing: 0) {
            HStack(spacing: 16) {
                Toggle("Тёмный документ" as String, isOn: $dark)
                Spacer()
                Button("Повторить" as String) { run += 1 }
            }
            .padding(12)
            Divider()
            DemoStageView(layout: layout, dark: dark)
                .id("\(dark)-\(run)")
                .frame(width: layout.size.width, height: layout.size.height)
                .background(dark ? Color(white: 0.12) : Color.white)
                .clipped()
        }
    }
}

#Preview("Caret overlay") {
    OverlayDemoView()
}
#endif
