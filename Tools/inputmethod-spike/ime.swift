// Spike: a minimal input method that inserts text it receives over distributed notifications.
// UNSAFE, experiment only: the channel is not authenticated. While this input method is selected, any process of this
// user can insert text and read up to 64 characters before the caret (README.md «Безопасность»). A product needs an XPC
// Mach service with `setCodeSigningRequirement` and replies on that connection only.
// Logs only lengths and timings, never the text.
import Cocoa
import InputMethodKit
import os

let log = Logger(subsystem: "com.grshn.inputmethod.SorokaSpike", category: "spike")
let notFound = NSRange(location: NSNotFound, length: NSNotFound)
let center = DistributedNotificationCenter.default()

@objc(SpikeController)
final class SpikeController: IMKInputController {
    nonisolated(unsafe) static weak var active: SpikeController?
    /// Last activated controller per client app: IMKit also activates background clients (an open panel of another app).
    nonisolated(unsafe) static var byBundle: [String: Weak] = [:]
    final class Weak { weak var value: SpikeController?; init(_ v: SpikeController) { value = v } }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        SpikeController.active = self
        let bundle = (sender as? IMKTextInput)?.bundleIdentifier() ?? "?"
        SpikeController.byBundle[bundle] = Weak(self)
        log.info("activate client=\(bundle, privacy: .public)")
        center.postNotificationName(.init("com.grshn.spike.activated"), object: bundle, userInfo: nil, deliverImmediately: true)
    }

    override func deactivateServer(_ sender: Any!) {
        log.info("deactivate")
        if SpikeController.active === self { SpikeController.active = nil }
        super.deactivateServer(sender)
    }

    /// Typing passes through untouched.
    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool { false }

    /// op: mark | insert | replace (`old` right before the caret → `text`) | caret (nothing changes).
    func perform(_ op: String, text: String, old: String) -> [String: String] {
        guard let client = client() else { return ["ok": "0", "why": "no client"] }
        var ok = true
        switch op {
        case "mark":
            client.setMarkedText(text, selectionRange: NSRange(location: (text as NSString).length, length: 0),
                                 replacementRange: notFound)
        case "insert":
            client.insertText(text, replacementRange: notFound)
        case "replace":
            let selection = client.selectedRange()
            let length = (old as NSString).length
            let range = NSRange(location: selection.location - length, length: length)
            if selection.location != NSNotFound, selection.location >= length,
               client.attributedSubstring(from: range)?.string == old {
                client.insertText(text, replacementRange: range)
            } else {
                ok = false
            }
        default:
            break
        }
        var rect = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &rect)
        let selection = client.selectedRange()
        var reply = ["ok": ok ? "1" : "0", "bundle": client.bundleIdentifier() ?? "?", "caret": NSStringFromRect(rect),
                     "selection": NSStringFromRange(selection)]
        if selection.location != NSNotFound {
            let start = max(0, selection.location - 64)
            if let preceding = client.attributedSubstring(from: NSRange(location: start, length: selection.location - start))?.string {
                reply["preceding"] = preceding
            }
        }
        log.info("\(op, privacy: .public) ok=\(ok) len=\(text.count) caret=\(NSStringFromRect(rect), privacy: .public)")
        return reply
    }
}

center.addObserver(forName: .init("com.grshn.spike.command"), object: nil, queue: .main) { note in
    let info = note.userInfo as? [String: String] ?? [:]
    var reply = MainActor.assumeIsolated {
        let target = info["front"].flatMap { SpikeController.byBundle[$0]?.value } ?? SpikeController.active
        return target?.perform(info["op"] ?? "", text: info["text"] ?? "", old: info["old"] ?? "")
            ?? ["ok": "0", "why": "not active"]
    }
    reply["id"] = info["id"]
    center.postNotificationName(.init("com.grshn.spike.reply"), object: nil, userInfo: reply, deliverImmediately: true)
}

let server = IMKServer(name: Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String,
                       bundleIdentifier: Bundle.main.bundleIdentifier)
log.info("server up")
withExtendedLifetime(server) { NSApplication.shared.run() }
