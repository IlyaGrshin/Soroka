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
    static func transientItem(_ text: String) -> NSPasteboardItem {
        let item = NSPasteboardItem()
        item.setString(text, forType: .string)
        item.setData(Data(), forType: transientType)
        item.setData(Data(), forType: concealedType)
        return item
    }

    /// False if the ⌘V keystroke could not be created (nothing was pasted).
    @MainActor @discardableResult
    func insertViaPasteboard(_ text: String) async -> Bool {
        let pasteboard = NSPasteboard.general
        let saved = pasteboard.pasteboardItems?.map { item in
            item.types.compactMap { type in item.data(forType: type).map { (type, $0) } }
        } ?? []
        pasteboard.clearContents()
        pasteboard.writeObjects([Self.transientItem(text)])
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

        try? await Task.sleep(for: clipboardRestoreDelay)
        // Restore only if nobody else touched the clipboard meanwhile.
        guard pasteboard.changeCount == changeCount else { return posted }
        pasteboard.clearContents()
        let items = saved.map { pairs in
            let item = NSPasteboardItem()
            for (type, data) in pairs { item.setData(data, forType: type) }
            return item
        }
        if !items.isEmpty { pasteboard.writeObjects(items) }
        return posted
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
}
