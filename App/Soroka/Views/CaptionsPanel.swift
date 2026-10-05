import AppKit
import SwiftUI

/// Live captions bar at the bottom of the screen: last ~2 lines of the other side's speech, click-through.
/// Committed text is white; the volatile tail (RU captions: words not yet agreed on) is dimmed.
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
        model.volatile = ""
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

    /// Committed text plus the current volatile tail (replaces the previous tail).
    func update(committed: String, volatile: String) {
        if !committed.isEmpty { append(committed) }
        model.volatile = volatile
        // Keep about two lines in total.
        let overflow = model.text.count + volatile.count - 160
        if overflow > 0 { model.text = String(model.text.dropFirst(min(overflow, model.text.count))) }
    }

    func setSpeaker(_ index: Int) {
        pendingSpeaker = index
    }

    func hide() { panel.orderOut(nil) }
}

@MainActor @Observable
final class CaptionsModel {
    var text = ""
    var volatile = ""
}

private struct CaptionsView: View {
    let model: CaptionsModel

    var body: some View {
        let tail = Text(model.volatile).foregroundStyle(.white.opacity(0.55))
        (model.text.isEmpty && model.volatile.isEmpty ? Text("…") : Text("\(model.text)\(tail)"))
            .font(.title3)
            .lineLimit(2, reservesSpace: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 16).padding(.vertical, 8)
            .background(.black.opacity(0.72), in: RoundedRectangle(cornerRadius: 10))
            .foregroundStyle(.white)
    }
}
