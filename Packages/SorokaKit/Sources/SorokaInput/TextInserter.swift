import AppKit
import ApplicationServices
import Synchronization
import SorokaCore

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

    public init(clipboardRestoreDelay: Duration = .milliseconds(250)) {
        self.clipboardRestoreDelay = clipboardRestoreDelay
    }

    public static var hasAccessibilityPermission: Bool { AXIsProcessTrusted() }

    public static func requestAccessibilityPermission() {
        let key = "AXTrustedCheckOptionPrompt"
        AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
    }

    /// Text of the focused element (the document or message being edited) plus its window title, capped at
    /// `maxLength` characters from the end — the source of context terms for recognition biasing.
    public func focusedText(maxLength: Int = 20_000) -> String? {
        guard let element = focusedElement() else { return nil }
        var parts: [String] = []
        if let window = attribute(element, kAXWindowAttribute), let title = attribute(window as! AXUIElement, kAXTitleAttribute) as? String {
            parts.append(title)
        }
        if let value = attribute(element, kAXValueAttribute) as? String { parts.append(String(value.suffix(maxLength))) }
        return parts.isEmpty ? nil : parts.joined(separator: "\n")
    }

    /// Text immediately left of the cursor in the focused element (for spacing/capitalization), if readable.
    public func precedingText(maxLength: Int = 64) -> String? {
        guard let element = focusedElement(),
              let value = attribute(element, kAXValueAttribute) as? String,
              let rangeValue = attribute(element, kAXSelectedTextRangeAttribute) else { return nil }
        var range = CFRange()
        guard AXValueGetValue(rangeValue as! AXValue, .cfRange, &range) else { return nil }
        let utf16 = value.utf16
        let end = min(range.location, utf16.count)
        let start = max(0, end - maxLength)
        let startIndex = utf16.index(utf16.startIndex, offsetBy: start)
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
        if !forcePasteboard, insertViaAccessibility(text) {
            return InsertionResult(method: .accessibility, bundleID: bundleID, completedAt: .now())
        }
        if let bundleID, !forcePasteboard { pasteboardApps.withLock { _ = $0.insert(bundleID) } }
        await insertViaPasteboard(text)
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
        guard !frontmostUsesPasteboard(), let element = focusedElement(),
              let value = attribute(element, kAXValueAttribute) as? String,
              let rangeValue = attribute(element, kAXSelectedTextRangeAttribute) else { return false }
        var caret = CFRange()
        guard AXValueGetValue(rangeValue as! AXValue, .cfRange, &caret), caret.length == 0 else { return false }
        let utf16 = Array(value.utf16), oldUnits = Array(old.utf16), newUnits = Array(new.utf16)
        let start = caret.location - oldUnits.count
        guard start >= 0, caret.location <= utf16.count, Array(utf16[start..<caret.location]) == oldUnits else { return false }
        func select(_ location: Int, _ length: Int) -> Bool {
            var range = CFRange(location: location, length: length)
            guard let axRange = AXValueCreate(.cfRange, &range) else { return false }
            return AXUIElementSetAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, axRange) == .success
        }
        guard select(start, oldUnits.count) else { return false }
        guard AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, new as CFString) == .success,
              let after = attribute(element, kAXValueAttribute) as? String else {
            _ = select(caret.location, 0)
            return false
        }
        let units = Array(after.utf16)
        let landed = start + newUnits.count <= units.count && Array(units[start..<start + newUnits.count]) == newUnits
            && units.count == utf16.count - oldUnits.count + newUnits.count
        if !landed, Array(units) == utf16 { _ = select(caret.location, 0) } // nothing changed: drop the selection
        return landed
    }

    /// Sets the selected text and verifies it landed by reading the value back.
    func insertViaAccessibility(_ text: String) -> Bool {
        guard let element = focusedElement() else { return false }
        var settable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(element, kAXSelectedTextAttribute as CFString, &settable) == .success,
              settable.boolValue else { return false }
        let before = (attribute(element, kAXValueAttribute) as? String)?.utf16.count
        guard AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, text as CFString) == .success else {
            return false
        }
        guard let before, let after = (attribute(element, kAXValueAttribute) as? String)?.utf16.count else {
            return false
        }
        return after != before || text.isEmpty
    }

    @MainActor
    func insertViaPasteboard(_ text: String) async {
        let pasteboard = NSPasteboard.general
        let saved = pasteboard.pasteboardItems?.map { item in
            item.types.compactMap { type in item.data(forType: type).map { (type, $0) } }
        } ?? []
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        let changeCount = pasteboard.changeCount

        let source = CGEventSource(stateID: .combinedSessionState)
        let vKey: CGKeyCode = 9
        let down = CGEvent(keyboardEventSource: source, virtualKey: vKey, keyDown: true)
        let up = CGEvent(keyboardEventSource: source, virtualKey: vKey, keyDown: false)
        down?.flags = .maskCommand
        up?.flags = .maskCommand
        down?.post(tap: .cgAnnotatedSessionEventTap)
        up?.post(tap: .cgAnnotatedSessionEventTap)

        try? await Task.sleep(for: clipboardRestoreDelay)
        // Restore only if nobody else touched the clipboard meanwhile.
        guard pasteboard.changeCount == changeCount else { return }
        pasteboard.clearContents()
        let items = saved.map { pairs in
            let item = NSPasteboardItem()
            for (type, data) in pairs { item.setData(data, forType: type) }
            return item
        }
        if !items.isEmpty { pasteboard.writeObjects(items) }
    }

    private func focusedElement() -> AXUIElement? {
        let system = AXUIElementCreateSystemWide()
        guard let value = attribute(system, kAXFocusedUIElementAttribute) else { return nil }
        return (value as! AXUIElement)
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
