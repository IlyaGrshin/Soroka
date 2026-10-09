import AppKit
import ApplicationServices
import Synchronization
import SorokaCore
import SorokaMetrics

/// How text reached the focused field.
public enum InsertionMethod: String, Sendable, Codable {
    case accessibility
    case pasteboard
}

public struct InsertionResult: Sendable {
    public var method: InsertionMethod
    public var bundleID: String?
    public var completedAt: Timestamp
}

/// Inserts text at the cursor of the frontmost app.
/// Accessibility (`kAXSelectedTextAttribute`) is preferred: it is faster and leaves the clipboard alone.
/// Apps where AX insertion silently fails (Electron, some web views) are detected by read-back verification
/// and remembered, so subsequent insertions go straight to Pasteboard + ⌘V.
public final class TextInserter: Sendable {
    private let pasteboardApps = Mutex<Set<String>>([])
    public let clipboardRestoreDelay: Duration
    /// Upper bound (seconds) of each Accessibility call to the focused element.
    public let messagingTimeout: Float

    public init(clipboardRestoreDelay: Duration = .milliseconds(250), messagingTimeout: Float = 0.25) {
        self.clipboardRestoreDelay = clipboardRestoreDelay
        self.messagingTimeout = messagingTimeout
    }

    public static var hasAccessibilityPermission: Bool { AXIsProcessTrusted() }

    public static func requestAccessibilityPermission() {
        let key = "AXTrustedCheckOptionPrompt"
        AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
    }

    /// Text of the focused element (the document or message being edited) plus its window title, capped at
    /// `maxLength` UTF-16 units from the end — the source of context terms for recognition biasing.
    /// Synchronous Accessibility IPC (bounded by `messagingTimeout` per call): call it off the main thread.
    public func focusedText(maxLength: Int = 20_000) -> String? {
        guard let element = focusedElement() else { return nil }
        var parts: [String] = []
        if let window = attribute(element, kAXWindowAttribute), let title = attribute(window as! AXUIElement, kAXTitleAttribute) as? String {
            parts.append(title)
        }
        // Only the tail of a long document crosses the IPC boundary (the whole value as a fallback).
        if let count = characterCount(element),
           let tail = string(element, CFRange(location: max(0, count - maxLength), length: min(count, maxLength))) {
            parts.append(tail)
        } else if let value = attribute(element, kAXValueAttribute) as? String {
            parts.append(String(value.suffix(maxLength)))
        }
        return parts.isEmpty ? nil : parts.joined(separator: "\n")
    }

    /// Text immediately left of the cursor in the focused element (for spacing/capitalization), if readable.
    public func precedingText(maxLength: Int = 64) -> String? {
        guard let element = focusedElement(), let caret = selectedRange(element) else { return nil }
        let start = max(0, caret.location - maxLength)
        if let text = string(element, CFRange(location: start, length: caret.location - start)) { return text }
        // Apps without kAXStringForRange (some Electron / web fields): cut it out of the whole value.
        guard let value = attribute(element, kAXValueAttribute) as? String else { return nil }
        let utf16 = value.utf16
        let end = min(caret.location, utf16.count)
        let from = max(0, end - maxLength)
        let startIndex = utf16.index(utf16.startIndex, offsetBy: from)
        let endIndex = utf16.index(utf16.startIndex, offsetBy: end)
        return String(utf16[startIndex..<endIndex])
    }

    /// The focused element, kept to read its text again later (developer data capture: the user's corrections).
    public func focusedField() -> FocusedField? {
        focusedElement().map(FocusedField.init)
    }

    @MainActor
    public func insert(_ text: String) async -> InsertionResult {
        let bundleID = NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        let forcePasteboard = bundleID.map { id in pasteboardApps.withLock { $0.contains(id) } } ?? false
        // Outcome counts only (telemetry: overall, never per app).
        if !forcePasteboard, insertViaAccessibility(text) {
            PerfRecorder.shared.record("insert.accessibility", 1)
            return InsertionResult(method: .accessibility, bundleID: bundleID, completedAt: .now())
        }
        if let bundleID, !forcePasteboard { pasteboardApps.withLock { _ = $0.insert(bundleID) } }
        let pasted = await insertViaPasteboard(text)
        PerfRecorder.shared.record(pasted ? "insert.pasteboard" : "insert.failed", 1)
        return InsertionResult(method: .pasteboard, bundleID: bundleID, completedAt: .now())
    }

    /// The frontmost app is known to need Pasteboard + ⌘V (AX insertion failed there before).
    public func frontmostUsesPasteboard() -> Bool {
        guard let id = NSWorkspace.shared.frontmostApplication?.bundleIdentifier else { return false }
        return pasteboardApps.withLock { $0.contains(id) }
    }

    /// Live insertion correction: if the focused field holds `old` right before an empty selection, selects it and
    /// replaces it with `new` (one AX set), verified by read-back. Never on pasteboard apps. On any failure the caret
    /// is put back where it was and false is returned.
    @MainActor
    public func replaceBeforeCaret(_ old: String, with new: String) -> Bool {
        guard !frontmostUsesPasteboard(), let element = focusedElement(), let caret = selectedRange(element),
              caret.length == 0, let count = characterCount(element) else { return false }
        let oldUnits = Array(old.utf16), newUnits = Array(new.utf16)
        let start = caret.location - oldUnits.count
        guard start >= 0, caret.location <= count,
              let before = string(element, CFRange(location: start, length: oldUnits.count)),
              Array(before.utf16) == oldUnits else { return false }
        func select(_ location: Int, _ length: Int) -> Bool {
            var range = CFRange(location: location, length: length)
            guard let axRange = AXValueCreate(.cfRange, &range) else { return false }
            return AXUIElementSetAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, axRange) == .success
        }
        guard select(start, oldUnits.count) else { return false }
        guard AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, new as CFString) == .success,
              let countAfter = characterCount(element) else {
            _ = select(caret.location, 0)
            return false
        }
        let landed = countAfter == count - oldUnits.count + newUnits.count
            && string(element, CFRange(location: start, length: newUnits.count)).map { Array($0.utf16) == newUnits } == true
        // Nothing changed: drop the selection.
        if !landed, countAfter == count,
           string(element, CFRange(location: start, length: oldUnits.count)).map({ Array($0.utf16) == oldUnits }) == true {
            _ = select(caret.location, 0)
        }
        return landed
    }

    /// Sets the selected text and verifies it landed by the field's length changing.
    func insertViaAccessibility(_ text: String) -> Bool {
        guard let element = focusedElement() else { return false }
        var settable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(element, kAXSelectedTextAttribute as CFString, &settable) == .success,
              settable.boolValue else { return false }
        let before = characterCount(element)
        guard AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, text as CFString) == .success else {
            return false
        }
        guard let before, let after = characterCount(element) else { return false }
        return after != before || text.isEmpty
    }

    /// Length of the element's text in UTF-16 units: `kAXNumberOfCharacters`, else the length of the whole value.
    private func characterCount(_ element: AXUIElement) -> Int? {
        if let number = attribute(element, kAXNumberOfCharactersAttribute) as? NSNumber { return number.intValue }
        return (attribute(element, kAXValueAttribute) as? String)?.utf16.count
    }

    /// Text in `range` (UTF-16 units): `kAXStringForRange`, else cut out of the whole value. nil if out of bounds.
    private func string(_ element: AXUIElement, _ range: CFRange) -> String? {
        guard range.location >= 0, range.length >= 0 else { return nil }
        var cfRange = range
        if let axRange = AXValueCreate(.cfRange, &cfRange) {
            var value: CFTypeRef?
            if AXUIElementCopyParameterizedAttributeValue(element, kAXStringForRangeParameterizedAttribute as CFString,
                                                          axRange, &value) == .success,
               let text = value as? String, text.utf16.count == range.length {
                return text
            }
        }
        guard let whole = attribute(element, kAXValueAttribute) as? String else { return nil }
        let utf16 = whole.utf16
        guard range.location + range.length <= utf16.count else { return nil }
        let from = utf16.index(utf16.startIndex, offsetBy: range.location)
        let to = utf16.index(from, offsetBy: range.length)
        return String(utf16[from..<to])
    }

    private func selectedRange(_ element: AXUIElement) -> CFRange? {
        guard let value = attribute(element, kAXSelectedTextRangeAttribute), CFGetTypeID(value) == AXValueGetTypeID() else { return nil }
        var range = CFRange()
        return AXValueGetValue(value as! AXValue, .cfRange, &range) ? range : nil
    }

    /// nspasteboard.org markers: clipboard managers (Paste, Raycast, Maccy, Alfred) skip items carrying them, so the
    /// dictated text is never recorded in their history (recognized text must not persist anywhere).
    static let transientType = NSPasteboard.PasteboardType("org.nspasteboard.TransientType")
    static let concealedType = NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType")

    /// The pasteboard item for one ⌘V: the text plus the transient and concealed markers (empty data, by convention).
    /// With `promise`, the text is provided lazily: `promise` learns when the target app reads it.
    static func transientItem(_ text: String, promise: PastePromise? = nil) -> NSPasteboardItem {
        let item = NSPasteboardItem()
        if let promise {
            item.setDataProvider(promise, forTypes: [.string])
        } else {
            item.setString(text, forType: .string)
        }
        item.setData(Data(), forType: transientType)
        item.setData(Data(), forType: concealedType)
        return item
    }

    /// The user's clipboard while dictated text sits on it: saved before the first ⌘V of a run, put back once
    /// `clipboardRestoreDelay` has passed after the last paste was read (each new paste pushes it back).
    private struct PendingRestore: @unchecked Sendable {
        var saved: [[(NSPasteboard.PasteboardType, Data)]]
        var changeCount: Int
        var task: Task<Void, Never>
    }
    private let pendingRestore = Mutex<PendingRestore?>(nil)

    /// False if the ⌘V keystroke could not be created (nothing was pasted). Returns once the target app has read
    /// the text (usually a few ms after ⌘V) or after `clipboardRestoreDelay` if it never does, so the next chunk
    /// can't replace the text before it is pasted. The user's clipboard comes back in the background.
    @MainActor @discardableResult
    func insertViaPasteboard(_ text: String) async -> Bool {
        let pasteboard = NSPasteboard.general
        let pending = pendingRestore.withLock { value in
            defer { value = nil }
            return value
        }
        pending?.task.cancel()
        // Still our previous chunk on the clipboard: keep the user's items saved before it.
        let saved = pending.flatMap { $0.changeCount == pasteboard.changeCount ? $0.saved : nil }
            ?? pasteboard.pasteboardItems?.map { item in
                item.types.compactMap { type in item.data(forType: type).map { (type, $0) } }
            } ?? []
        let promise = PastePromise(text)
        pasteboard.clearContents()
        pasteboard.writeObjects([Self.transientItem(text, promise: promise)])
        let changeCount = pasteboard.changeCount

        let source = CGEventSource(stateID: .combinedSessionState)
        let vKey: CGKeyCode = 9
        let down = CGEvent(keyboardEventSource: source, virtualKey: vKey, keyDown: true)
        let up = CGEvent(keyboardEventSource: source, virtualKey: vKey, keyDown: false)
        down?.flags = .maskCommand
        up?.flags = .maskCommand
        down?.post(tap: .cgAnnotatedSessionEventTap)
        up?.post(tap: .cgAnnotatedSessionEventTap)
        let posted = down != nil && up != nil

        if await promise.read(timeout: clipboardRestoreDelay) {
            PerfRecorder.shared.record("insert.pasteboard_read_ms", promise.readMilliseconds ?? 0)
        }
        let delay = clipboardRestoreDelay
        let task = Task { @MainActor [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled, let self else { return }
            let mine = self.pendingRestore.withLock { value -> PendingRestore? in
                guard value?.changeCount == changeCount else { return nil }
                defer { value = nil }
                return value
            }
            // Restore only if nobody else touched the clipboard meanwhile.
            guard let mine, pasteboard.changeCount == mine.changeCount else { return }
            Self.restore(mine.saved, to: pasteboard)
        }
        pendingRestore.withLock { $0 = PendingRestore(saved: saved, changeCount: changeCount, task: task) }
        return posted
    }

    @MainActor
    private static func restore(_ saved: [[(NSPasteboard.PasteboardType, Data)]], to pasteboard: NSPasteboard) {
        pasteboard.clearContents()
        let items = saved.map { pairs in
            let item = NSPasteboardItem()
            for (type, data) in pairs { item.setData(data, forType: type) }
            return item
        }
        if !items.isEmpty { pasteboard.writeObjects(items) }
    }

    /// The focused element, with every later call to it bounded by `messagingTimeout` (a hung app costs at most that
    /// per call instead of the 6 s default, on the main thread for insertion). The timeout is set on the element, not
    /// on the system-wide object (that would change the process-wide default).
    private func focusedElement() -> AXUIElement? {
        let system = AXUIElementCreateSystemWide()
        guard let value = attribute(system, kAXFocusedUIElementAttribute), CFGetTypeID(value) == AXUIElementGetTypeID() else {
            return nil
        }
        let element = value as! AXUIElement
        AXUIElementSetMessagingTimeout(element, messagingTimeout)
        return element
    }

    private func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
    }
}

/// A text element (AX) whose value can be read again later. Accessibility calls are synchronous IPC to the app.
public final class FocusedField: @unchecked Sendable {
    let element: AXUIElement

    init(_ element: AXUIElement) { self.element = element }

    /// Full text of the element, if the app exposes it.
    public var value: String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &value) == .success else { return nil }
        return value as? String
    }

    /// Length of the text in UTF-16 units (`kAXNumberOfCharacters`), if the app exposes it.
    public var characterCount: Int? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXNumberOfCharactersAttribute as CFString, &value) == .success else {
            return nil
        }
        return (value as? NSNumber)?.intValue
    }

    /// A password field (`AXSecureTextField`): never read.
    public var isSecure: Bool {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSubroleAttribute as CFString, &value) == .success else { return false }
        return value as? String == kAXSecureTextFieldSubrole
    }

    /// Caret / selection in UTF-16 units.
    public var selectedRange: Range<Int>? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &value) == .success,
              let value, CFGetTypeID(value) == AXValueGetTypeID() else { return nil }
        var range = CFRange()
        guard AXValueGetValue(value as! AXValue, .cfRange, &range) else { return nil }
        return range.location..<range.location + range.length
    }

    /// Process of the element's app.
    public var pid: pid_t? {
        var pid: pid_t = 0
        return AXUIElementGetPid(element, &pid) == .success ? pid : nil
    }

    /// Same element (e.g. the focused field now vs the one read earlier).
    public func isSame(as other: FocusedField) -> Bool { CFEqual(element, other.element) }

    public enum Read: Sendable {
        /// `text` starts at UTF-16 offset `start`.
        case text(start: Int, String)
        /// No `kAXStringForRange` and the whole value is longer than allowed.
        case tooLong
        case unreadable
    }

    /// Text in `range` (UTF-16 units, clamped to the text) through `kAXStringForRange`, so a long buffer (a
    /// terminal's scrollback) is read only around the part needed; apps without it give the whole value, cut,
    /// when it is at most `wholeValueLimit` long.
    public func text(in range: Range<Int>, wholeValueLimit: Int) -> Read {
        let count = characterCount
        if let count {
            let lower = min(max(0, range.lowerBound), count), upper = min(max(lower, range.upperBound), count)
            var cfRange = CFRange(location: lower, length: upper - lower)
            var value: CFTypeRef?
            if let axRange = AXValueCreate(.cfRange, &cfRange),
               AXUIElementCopyParameterizedAttributeValue(element, kAXStringForRangeParameterizedAttribute as CFString,
                                                          axRange, &value) == .success,
               let text = value as? String, text.utf16.count == upper - lower {
                return .text(start: lower, text)
            }
            if count > wholeValueLimit { return .tooLong }
        }
        guard let whole = value else { return .unreadable }
        let utf16 = whole.utf16
        guard utf16.count <= wholeValueLimit else { return .tooLong }
        let lower = min(max(0, range.lowerBound), utf16.count), upper = min(max(lower, range.upperBound), utf16.count)
        let from = utf16.index(utf16.startIndex, offsetBy: lower)
        return .text(start: lower, String(decoding: Array(utf16[from..<utf16.index(from, offsetBy: upper - lower)]), as: UTF16.self))
    }
}

/// Provides the dictated text when an app first reads it from the pasteboard (lazy data), so the inserter knows
/// the ⌘V landed instead of guessing with a fixed delay (Handy: `declareTypes:owner:`). Clipboard managers that
/// honour the transient/concealed markers check types only and never trigger it.
final class PastePromise: NSObject, NSPasteboardItemDataProvider, @unchecked Sendable {
    private let text: String
    private let posted = ContinuousClock.now
    private struct State {
        var readAt: ContinuousClock.Instant?
        var timedOut = false
        var waiter: CheckedContinuation<Bool, Never>?
    }
    private let state = Mutex(State())

    init(_ text: String) {
        self.text = text
    }

    func pasteboard(_ pasteboard: NSPasteboard?, item: NSPasteboardItem, provideDataForType type: NSPasteboard.PasteboardType) {
        item.setString(text, forType: type)
        let waiter = state.withLock { state -> CheckedContinuation<Bool, Never>? in
            if state.readAt == nil { state.readAt = .now }
            defer { state.waiter = nil }
            return state.waiter
        }
        waiter?.resume(returning: true)
    }

    /// Time from creation (just before ⌘V) to the first read.
    var readMilliseconds: Double? {
        state.withLock { $0.readAt }.map { instant in
            let parts = posted.duration(to: instant).components
            return Double(parts.seconds) * 1000 + Double(parts.attoseconds) / 1e15
        }
    }

    /// True once the text was read; false after `timeout` without a read.
    func read(timeout: Duration) async -> Bool {
        let timer = Task { [weak self] in
            try? await Task.sleep(for: timeout)
            let waiter = self?.state.withLock { state -> CheckedContinuation<Bool, Never>? in
                state.timedOut = true
                defer { state.waiter = nil }
                return state.waiter
            }
            waiter?.resume(returning: false)
        }
        defer { timer.cancel() }
        return await withCheckedContinuation { continuation in
            let done = state.withLock { state -> Bool? in
                if state.readAt != nil { return true }
                if state.timedOut { return false }
                state.waiter = continuation
                return nil
            }
            if let done { continuation.resume(returning: done) }
        }
    }
}
