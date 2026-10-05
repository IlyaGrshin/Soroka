import AppKit
import SorokaCore
import SwiftUI

/// Target app for the automated dictation latency stand: a text view that logs, with
/// `mach_continuous_time`, the moment inserted text becomes visible. Log path: `SOROKA_TESTHOST_LOG`
/// (JSON lines: {"t": ticks, "length": n, "text": "..."}).
@main
struct TestHostApp: App {
    var body: some Scene {
        WindowGroup("Soroka Test Host") {
            LoggingTextView()
                .frame(minWidth: 480, minHeight: 240)
        }
    }
}

struct LoggingTextView: NSViewRepresentable {
    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        let textView = scroll.documentView as! NSTextView
        textView.font = .systemFont(ofSize: 15)
        textView.delegate = context.coordinator
        DispatchQueue.main.async { textView.window?.makeFirstResponder(textView) }
        return scroll
    }

    func updateNSView(_ nsView: NSScrollView, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator: NSObject, NSTextViewDelegate {
        private let log: FileHandle? = {
            guard let path = ProcessInfo.processInfo.environment["SOROKA_TESTHOST_LOG"] else { return nil }
            FileManager.default.createFile(atPath: path, contents: nil)
            return FileHandle(forWritingAtPath: path)
        }()

        func textDidChange(_ notification: Notification) {
            guard let textView = notification.object as? NSTextView else { return }
            let ticks = Timestamp.now().ticks
            // Visible = after the next display refresh; record both the change and the commit.
            let entry: [String: Any] = ["t": ticks, "length": textView.string.utf16.count, "text": textView.string]
            if let data = try? JSONSerialization.data(withJSONObject: entry) {
                log?.write(data + Data("\n".utf8))
            }
        }
    }
}
