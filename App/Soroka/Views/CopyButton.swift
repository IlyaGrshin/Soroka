import AppKit
import SwiftUI

enum Clipboard {
    static func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}

/// Copy button whose icon turns into a checkmark for a moment after copying. `copied` is shared with the caller, so a
/// context-menu copy shows the same feedback.
struct CopyButton: View {
    let title: LocalizedStringKey
    @Binding var copied: Bool
    let copy: () -> Void
    @Environment(\.menuHeaderReveal) private var menuReveal

    var body: some View {
        if menuReveal == nil {
            button.buttonStyle(.borderless)
        } else {
            // `MenuBarPanel` scales the card from a point; AppKit draws the borderless style and misplaces it there.
            button.buttonStyle(.plain).foregroundStyle(.secondary)
        }
    }

    private var button: some View {
        Button(title, systemImage: copied ? "checkmark" : "doc.on.doc") {
            copy()
            copied = true
        }
        .labelStyle(.iconOnly)
        .contentTransition(.symbolEffect(.replace))
        .help(copied ? Text("Скопировано") : Text(title))
        .task(id: copied) {
            guard copied else { return }
            AccessibilityNotification.Announcement(String(localized: "Скопировано")).post()
            try? await Task.sleep(for: .seconds(1.2))
            copied = false
        }
    }
}
