import AppKit
import SwiftUI

/// Live captions bar at the bottom of the screen: last ~2 lines of the other side's speech, click-through.
@MainActor
final class CaptionsPanel {
    private let panel: NSPanel
    private let model = CaptionsModel()

    init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 720, height: 64),
                        styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: true)
        panel.isFloatingPanel = true
        panel.level = .statusBar
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = NSHostingView(rootView: CaptionsView(model: model))
    }

    func show() {
        model.text = ""
        speaker = nil
        pendingSpeaker = nil
        if let screen = NSScreen.main?.visibleFrame {
            panel.setFrame(NSRect(x: screen.midX - 360, y: screen.minY + 40, width: 720, height: 64), display: true)
        }
        panel.orderFrontRegardless()
    }

    private var speaker: Int?
    private var pendingSpeaker: Int?

    func append(_ piece: String) {
        // Mark a speaker change at the next caption piece ("— " starts a new speaker's line).
        if let next = pendingSpeaker, next != speaker {
            if speaker != nil { model.text += "\n— " }
            speaker = next
        }
        model.text = String((model.text + piece).suffix(160))
    }

    func setSpeaker(_ index: Int) {
        pendingSpeaker = index
    }

    func hide() { panel.orderOut(nil) }
}

@MainActor @Observable
final class CaptionsModel {
    var text = ""
}

private struct CaptionsView: View {
    let model: CaptionsModel

    var body: some View {
        Text(model.text.isEmpty ? "…" : model.text)
            .font(.title3)
            .lineLimit(2, reservesSpace: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 16).padding(.vertical, 8)
            .background(.black.opacity(0.72), in: RoundedRectangle(cornerRadius: 10))
            .foregroundStyle(.white)
    }
}
