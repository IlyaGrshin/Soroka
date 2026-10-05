import AppKit
import SorokaInput
import SwiftUI

/// Floating hint under the caret with the not-yet-final dictation text. Never takes focus, ignores clicks.
@MainActor
final class PartialHUD {
    private let panel: NSPanel
    private let model = HUDModel()

    init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 360, height: 40),
                        styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: true)
        panel.isFloatingPanel = true
        panel.level = .statusBar
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = false // the glass draws its own
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        panel.contentView = NSHostingView(rootView: HUDView(model: model))
    }

    func show(_ text: String) {
        guard !text.isEmpty else { hide(); return }
        model.text = text
        let size = panel.contentView?.fittingSize ?? NSSize(width: 360, height: 40)
        let origin: NSPoint
        if let caret = CaretLocator.caretRect() {
            origin = NSPoint(x: caret.minX, y: caret.minY - size.height - 6)
        } else if let screen = NSScreen.main?.visibleFrame {
            origin = NSPoint(x: screen.midX - size.width / 2, y: screen.minY + 80)
        } else {
            origin = .zero
        }
        panel.setFrame(NSRect(origin: origin, size: size), display: true)
        panel.orderFrontRegardless()
    }

    func hide() {
        panel.orderOut(nil)
        model.text = ""
    }
}

@MainActor @Observable
final class HUDModel {
    var text = ""
}

struct HUDView: View {
    let model: HUDModel

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "waveform")
                .symbolEffect(.variableColor.iterative.dimInactiveLayers)
                .foregroundStyle(.tint)
            Text(model.text)
                .lineLimit(2)
                .foregroundStyle(.secondary)
                .contentTransition(.opacity)
        }
        .font(.callout)
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(maxWidth: 480, alignment: .leading)
        .fixedSize(horizontal: false, vertical: true)
        .glassEffect(.regular, in: .capsule)
        .padding(6) // room for the glass shadow inside the panel
    }
}

#if DEBUG
#Preview("Подсказка") {
    let model = HUDModel()
    model.text = "привет это проверка диктовки"
    return HUDView(model: model).padding(30)
}
#endif
