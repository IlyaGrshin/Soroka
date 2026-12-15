#if DEBUG
import AppKit
import Carbon
import os
import SorokaInput

/// Experiment (developer settings → Текст → «Вставка через метод ввода»): dictation goes into the field through the
/// prototype input method `SorokaSpike` instead of Accessibility, so macOS 27.3's «Обход защиты системы и приложений»
/// is not needed. The input method is enabled only for the dictation (so it never shows among the user's input
/// sources): the key press enables and selects it, the end of the dictation selects the user's source back and disables
/// it. The caret for the overlay comes from the input method too.
///
/// The switching runs in the helper `imswitch` (~/Library/Application Support/Soroka/dev; run from inside the input
/// method's bundle it would count as the input method itself), not here: `TISSelectInputSource` in a GUI app changes
/// that app's own input context, in a plain process the frontmost app's. Enabling a third-party input source the
/// public way takes 2–5 s (macOS resolves the bundle's quarantine first); the helper uses the private
/// `TISEnableInputSourceWithOptions(source, 0x2)`, ~5 ms (plan.md «macOS 27.3»).
///
/// The prototype lives outside the repo (installed by hand in ~/Library/Input Methods, plan.md «macOS 27.3») and
/// talks over distributed notifications: any process can read them, so this stays a Soroka Dev experiment.
@MainActor
final class InputMethodBridge {
    static let shared = InputMethodBridge()
    static let sourceID = "com.grshn.inputmethod.SorokaSpike"
    private nonisolated static let helper = URL(fileURLWithPath: NSHomeDirectory())
        .appending(path: "Library/Application Support/Soroka/dev/imswitch")

    static var isEnabled: Bool { UserDefaults.standard.bool(forKey: SettingsKey.inputMethodInsertion) }
    static var isInstalled: Bool { source != nil && FileManager.default.isExecutableFile(atPath: helper.path) }

    /// Switched to the input method for the current dictation.
    private(set) var isActive = false
    /// Up to 64 characters left of the caret, from the last reply (`precedingText` is synchronous).
    private(set) var precedingText: String?
    /// The user's input source before the dictation (`imswitch on` prints it).
    private var previousID: String?
    private var requests = 0
    private let log = Logger(subsystem: "com.grshn.soroka", category: "inputmethod")

    /// Key press: enable and select the input method, until it is connected to the focused field (≤ ~0.5 s).
    func begin() async {
        guard Self.isEnabled, Self.isInstalled else { return }
        isActive = true
        precedingText = nil
        let output = await Self.run(["on"])
        previousID = output.split(separator: "\n").first { $0.hasPrefix("previous ") }.map { String($0.dropFirst(9)) }
        log.info("begin: \(output.split(separator: "\n").last.map(String.init) ?? "no output", privacy: .public)")
        _ = await send("caret")
    }

    /// The dictation is over (inserted, cancelled or failed): back to the user's input source.
    func end() {
        guard isActive else { return }
        isActive = false
        precedingText = nil
        let arguments = ["off"] + (previousID.map { [$0] } ?? [])
        previousID = nil
        Task { _ = await Self.run(arguments) }
    }

    func insert(_ text: String) async -> Bool {
        await send("insert", text: text)?["ok"] == "1"
    }

    func replaceBeforeCaret(_ old: String, with new: String) async -> Bool {
        await send("replace", text: new, old: old)?["ok"] == "1"
    }

    /// The caret as the input method's client reports it; nil when not switched or not connected.
    func locate() async -> CaretLocation? {
        guard isActive, let reply = await send("caret"), reply["ok"] == "1",
              let rect = reply["caret"].map(NSRectFromString), rect.height > 0 else { return nil }
        let caret = CGRect(x: rect.minX, y: rect.minY, width: 0, height: rect.height)
        let top = NSScreen.screens.first?.frame.maxY ?? 0
        let app = NSWorkspace.shared.frontmostApplication
        return CaretLocation(rect: caret, quartzRect: CGRect(x: caret.minX, y: top - caret.maxY, width: 0, height: caret.height),
                             method: .boundsForRange, pid: app?.processIdentifier, bundleID: reply["bundle"] ?? app?.bundleIdentifier,
                             role: nil, isSecure: false)
    }

    private func send(_ op: String, text: String = "", old: String = "") async -> [String: String]? {
        guard isActive else { return nil }
        requests += 1
        let id = String(requests)
        let info = ["op": op, "text": text, "old": old, "id": id,
                    "front": NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""]
        let reply = await Reply(name: "com.grshn.spike.reply", id: id).wait(.milliseconds(500)) {
            DistributedNotificationCenter.default().postNotificationName(
                .init("com.grshn.spike.command"), object: nil, userInfo: info, deliverImmediately: true)
        }
        if let preceding = reply?["preceding"] { precedingText = preceding }
        return reply
    }

    private static var source: TISInputSource? {
        let filter = [kTISPropertyInputSourceID as String: sourceID] as CFDictionary
        return (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource])?.first
    }

    /// Runs the switching helper off the main thread; its standard output.
    private nonisolated static func run(_ arguments: [String]) async -> String {
        await Task.detached(priority: .userInitiated) {
            let process = Process()
            process.executableURL = helper
            process.arguments = arguments
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = FileHandle.nullDevice
            guard (try? process.run()) != nil else { return "" }
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return String(bytes: data, encoding: .utf8) ?? ""
        }.value
    }
}

/// One distributed notification from the input method (a reply with `id`, or any activation), or nil on timeout.
@MainActor
private final class Reply {
    private let name: String
    private let id: String?
    private var continuation: CheckedContinuation<[String: String]?, Never>?
    private var token: NSObjectProtocol?

    init(name: String, id: String?) {
        self.name = name
        self.id = id
    }

    func wait(_ timeout: Duration, after post: () -> Void) async -> [String: String]? {
        await withCheckedContinuation { continuation in
            self.continuation = continuation
            let id = id
            token = DistributedNotificationCenter.default().addObserver(forName: .init(name), object: nil, queue: .main) { [weak self] note in
                var info = note.userInfo as? [String: String] ?? [:]
                if let bundle = note.object as? String { info["bundle"] = bundle }
                guard id == nil || info["id"] == id else { return }
                MainActor.assumeIsolated { self?.finish(info) }
            }
            post()
            Task { [weak self] in
                try? await Task.sleep(for: timeout)
                self?.finish(nil)
            }
        }
    }

    private func finish(_ info: [String: String]?) {
        guard let continuation else { return }
        self.continuation = nil
        if let token { DistributedNotificationCenter.default().removeObserver(token) }
        token = nil
        continuation.resume(returning: info)
    }
}

#else
import SorokaInput

/// Release: the developer experiment is off, so callers use it without `#if DEBUG`.
@MainActor
final class InputMethodBridge {
    static let shared = InputMethodBridge()
    var isActive: Bool { false }
    var precedingText: String? { nil }
    func begin() async {}
    func end() {}
    func insert(_ text: String) async -> Bool { false }
    func replaceBeforeCaret(_ old: String, with new: String) async -> Bool { false }
    func locate() async -> CaretLocation? { nil }
}
#endif
