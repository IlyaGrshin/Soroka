import AppKit
import ApplicationServices
import Darwin
import Foundation
import Synchronization

/// How the caret position was found, best first.
public enum CaretMethod: String, Sendable, Codable, CaseIterable {
    /// `AXBoundsForRange` of the collapsed selected range (AppKit, Catalyst, Qt, Terminal, most native apps).
    case boundsForRange
    /// `AXBoundsForRange` of the character next to the caret, for apps that answer nothing for zero-length ranges.
    case characterBounds
    /// `AXBoundsForRange` on the `AXStaticText` run holding the caret (Chromium contenteditable: Slack, Discord, Notion…).
    case textRunBounds
    /// `AXSelectedTextMarkerRange` → `AXBoundsForTextMarkerRange` (WebKit, Chromium, Electron, Firefox web content).
    case textMarker
    /// Leading edge of the focused text element's frame: the line is unknown, the field is not.
    case focusedElement
    /// Mouse pointer: nothing focused exposes geometry.
    case mouse

    /// The rect is the real insertion point (not a guess from the field or pointer).
    public var isPrecise: Bool {
        switch self {
        case .boundsForRange, .characterBounds, .textRunBounds, .textMarker: true
        case .focusedElement, .mouse: false
        }
    }
}

/// Where the text cursor of the focused field is, and how we know.
public struct CaretLocation: Sendable, Equatable {
    /// Caret rect in AppKit global screen coordinates (points, bottom-left origin). Width is 0: x is the insertion point.
    public var rect: CGRect
    /// Same rect in Quartz / Accessibility global coordinates (top-left origin of the primary display).
    public var quartzRect: CGRect
    public var method: CaretMethod
    public var pid: pid_t?
    public var bundleID: String?
    /// AX role of the element the rect came from (e.g. AXTextArea, AXTextField, AXWebArea).
    public var role: String?
    /// Password field: show no recognized text near it.
    public var isSecure: Bool
}

/// Locates the text caret of the focused field in any app, with a fallback chain:
///
/// 1. `AXBoundsForRange` on the collapsed selection (then on the adjacent character);
/// 2. text markers: `AXSelectedTextMarkerRange` + `AXBoundsForTextMarkerRange` on the element or its web area;
/// 3. if 1–2 failed in a Chromium/Electron app not yet touched: turn its accessibility tree on once per pid
///    (`AXManualAccessibility` = true — Electron's documented switch for assistive apps; reading the app's
///    `AXRole`, which Chromium treats as an AT signal; optionally `AXEnhancedUserInterface`), wait briefly, retry 1–2;
/// 4. leading edge of the focused text element's frame;
/// 5. the mouse pointer.
///
/// Every rect is validated (finite, non-empty, caret-sized, on a display, inside the focused element) before use.
/// Thread-safe and synchronous: AX calls are IPC to the target app (bounded by `messagingTimeout`), so call it
/// off the main thread where latency matters.
public final class CaretLocator: Sendable {
    public struct Options: Sendable {
        /// Return the pointer location when nothing better is known (otherwise nil).
        public var allowMouseFallback = true
        /// After turning on an app's accessibility tree, wait this long and retry once (nil: report the
        /// fallback now; the next call will see the tree). Chromium builds the tree asynchronously.
        public var retryAfterEnabling: Duration? = .milliseconds(120)
        /// Also set `AXEnhancedUserInterface` on Chromium browsers (Chrome, Edge, Brave, Arc…), which ignore
        /// `AXManualAccessibility`: without it Chrome exposes no focused element at all. It is what VoiceOver sets;
        /// Chrome builds its tree ~2 s later (a deliberate delay in chrome_browser_application_mac.mm). While it is
        /// on, AppKit animates that app's AX-driven window moves, which window managers (Rectangle, Magnet) work
        /// around by toggling it off around a move.
        public var enhancedUserInterfaceForChromium = true
        /// Upper bound for each AX request to the target app (seconds).
        public var messagingTimeout: Float = 0.25

        public init() {}
    }

    public static let shared = CaretLocator()

    private struct AppInfo: Sendable {
        var bundleID: String?
        var kind: AppKind
        var enabled = false
    }

    enum AppKind: Sendable { case apple, electron, chromium, other }

    private let apps = Mutex<[pid_t: AppInfo]>([:])

    public init() {}

    /// Precise or element-based caret rect in AppKit coordinates, or nil (no pointer fallback).
    public static func caretRect() -> CGRect? {
        var options = Options()
        options.allowMouseFallback = false
        options.retryAfterEnabling = nil
        return shared.locate(options)?.rect
    }

    /// Turns on a Chromium browser's accessibility tree ahead of time (call when an app is activated): Chrome
    /// builds it ~2 s after the request, so doing it on Fn would miss the first dictation. Electron apps answer
    /// within ~100 ms and are switched on lazily by `locate` (sparing apps the user never dictates into). Once per pid.
    public func prepareFrontmostApp(_ options: Options = Options()) {
        guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier,
              pid != ProcessInfo.processInfo.processIdentifier else { return }
        let info = appInfo(pid: pid)
        guard info.kind == .chromium, !info.enabled else { return }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, options.messagingTimeout)
        enableAccessibility(pid: pid, app: app, kind: info.kind, options: options)
    }

    /// Turns on the frontmost app's accessibility tree now if `locate` hasn't yet (once per pid), so its fields can
    /// be read (vocabulary learning snapshots the field at the key press, possibly before the overlay's `locate`).
    /// True if it was just turned on: Electron answers ~100 ms later.
    public func enableFrontmostApp(_ options: Options = Options()) -> Bool {
        guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier,
              pid != ProcessInfo.processInfo.processIdentifier else { return false }
        let info = appInfo(pid: pid)
        guard info.kind != .apple, !info.enabled else { return false }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, options.messagingTimeout)
        enableAccessibility(pid: pid, app: app, kind: info.kind, options: options)
        return true
    }

    public func locate(_ options: Options = Options()) -> CaretLocation? {
        let displays = Self.activeDisplays()
        let primaryHeight = CGDisplayBounds(CGMainDisplayID()).height
        let system = AXUIElementCreateSystemWide()

        var appElement: AXUIElement?
        var pid: pid_t?
        if let app = Self.element(system, kAXFocusedApplicationAttribute) {
            var p: pid_t = 0
            if AXUIElementGetPid(app, &p) == .success { pid = p }
            appElement = app
        } else if let front = NSWorkspace.shared.frontmostApplication?.processIdentifier {
            // The system-wide element often answers kAXErrorCannotComplete (seen on macOS 27 for every app).
            pid = front
            appElement = AXUIElementCreateApplication(front)
        }
        if let appElement { AXUIElementSetMessagingTimeout(appElement, options.messagingTimeout) }
        let info = pid.map(appInfo)

        func finish(_ quartz: CGRect, _ method: CaretMethod, _ element: AXUIElement?) -> CaretLocation {
            let role = element.flatMap { Self.string($0, kAXRoleAttribute) }
            let subrole = element.flatMap { Self.string($0, kAXSubroleAttribute) }
            return CaretLocation(rect: CaretGeometry.appKitRect(fromQuartz: quartz, primaryHeight: primaryHeight),
                                 quartzRect: quartz, method: method, pid: pid, bundleID: info?.bundleID, role: role,
                                 isSecure: subrole == kAXSecureTextFieldSubrole as String || role == "AXSecureTextField")
        }

        var focused = focusedElement(app: appElement, system: system, timeout: options.messagingTimeout)
        if let focused, let (rect, method) = preciseCaret(in: focused, displays: displays) {
            return finish(rect, method, focused)
        }

        // Chromium / Electron keep their web content's accessibility tree off until an assistive app asks.
        if let pid, let appElement, let info, info.kind != .apple, !info.enabled {
            enableAccessibility(pid: pid, app: appElement, kind: info.kind, options: options)
            if let delay = options.retryAfterEnabling {
                // Two short waits: Electron usually answers within ~100 ms, big pages need longer.
                for _ in 0..<2 {
                    Thread.sleep(forTimeInterval: delay / .seconds(1))
                    focused = focusedElement(app: appElement, system: system, timeout: options.messagingTimeout)
                    if let focused, let (rect, method) = preciseCaret(in: focused, displays: displays) {
                        return finish(rect, method, focused)
                    }
                }
            }
        }

        if let focused, Self.isTextLike(focused) {
            // The line the caret is on (text-marker bounds of a collapsed selection that came back line-wide)
            // beats the field's frame: right y, x at the line start.
            if let line = markerLine(in: focused), let caret = CaretGeometry.caret(fromQuartz: line, displays: displays) {
                return finish(caret, .focusedElement, focused)
            }
            if let frame = Self.frame(of: focused), let caret = CaretGeometry.caret(atLeadingEdgeOf: frame),
               CaretGeometry.caret(fromQuartz: caret, displays: displays) != nil {
                return finish(caret, .focusedElement, focused)
            }
        }
        if options.allowMouseFallback, let point = CGEvent(source: nil)?.location {
            return finish(CaretGeometry.caret(atMouse: point), .mouse, nil)
        }
        return nil
    }

    // MARK: - Precise methods

    private func preciseCaret(in element: AXUIElement, displays: [CGRect]) -> (CGRect, CaretMethod)? {
        let frame = Self.frame(of: element)
        if let result = rangeCaret(in: element, displays: displays, frame: frame) { return result }
        if let rect = runCaret(in: element, displays: displays, frame: frame) { return (rect, .textRunBounds) }
        // Text markers live on the field itself in Chromium/Firefox, on the enclosing web area in WebKit.
        var current: AXUIElement? = element
        for _ in 0..<6 {
            guard let candidate = current else { break }
            if let rect = markerCaret(in: candidate, displays: displays, frame: frame) { return (rect, .textMarker) }
            if Self.string(candidate, kAXRoleAttribute) == "AXWebArea" { break }
            current = Self.element(candidate, kAXParentAttribute)
        }
        if let rect = emptyFieldCaret(in: element, displays: displays) { return (rect, .textMarker) }
        return nil
    }

    /// Chromium editables (contenteditable: Slack, Discord, Notion, Telegram Web, Gmail; `<textarea>` in some
    /// builds) answer `AXBoundsForRange` with garbage on the editable itself, but precisely on its `AXStaticText`
    /// descendants. Map the selection offset into those runs and ask the right one.
    func runCaret(in element: AXUIElement, displays: [CGRect], frame: CGRect?) -> CGRect? {
        guard let selection = Self.range(element, kAXSelectedTextRangeAttribute),
              let text = Self.string(element, kAXValueAttribute), !text.isEmpty else { return nil }
        let runs = Self.staticTexts(under: element)
        guard !runs.isEmpty,
              let (index, offset) = CaretGeometry.textRun(containing: max(0, selection.location), in: text,
                                                          runs: runs.map(\.text)) else { return nil }
        guard let rect = Self.bounds(runs[index].element, CFRange(location: offset, length: 0)) else { return nil }
        return CaretGeometry.caret(fromQuartz: rect, displays: displays, element: frame)
    }

    func markerCaret(in element: AXUIElement, displays: [CGRect], frame: CGRect?) -> CGRect? {
        guard let rect = collapsedMarkerBounds(in: element) else { return nil }
        return CaretGeometry.caret(fromQuartz: rect, displays: displays, element: frame)
    }

    /// Bounds of the selection's start as a collapsed text-marker range (public `AXTextMarkerRange` API, so it works
    /// for Chromium too, which lacks WebKit's `AXStartTextMarkerForTextMarkerRange`).
    private func collapsedMarkerBounds(in element: AXUIElement) -> CGRect? {
        guard let value = Self.value(element, "AXSelectedTextMarkerRange"),
              CFGetTypeID(value) == AXTextMarkerRangeGetTypeID() else { return nil }
        let range = value as! AXTextMarkerRange
        let start = AXTextMarkerRangeCopyStartMarker(range)
        let collapsed = AXTextMarkerRangeCreate(nil, start, start)
        return Self.parameterized(element, "AXBoundsForTextMarkerRange", collapsed).flatMap(Self.rect)
    }

    /// Chromium answers a collapsed selection in an empty editable with the whole line box: in an empty field
    /// the caret is at that line's start. (Not Monaco's hidden `inputarea`, which is always empty.)
    private func emptyFieldCaret(in element: AXUIElement, displays: [CGRect]) -> CGRect? {
        guard (Self.int(element, kAXNumberOfCharactersAttribute) ?? Int.max) <= 1,
              (Self.string(element, kAXValueAttribute) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !Self.isMonacoInput(element), let line = markerLine(in: element) else { return nil }
        return CaretGeometry.caret(fromQuartz: line, displays: displays)
    }

    /// Line-wide text-marker answer (x = line start), if that is what the app gives.
    private func markerLine(in element: AXUIElement) -> CGRect? {
        guard let rect = collapsedMarkerBounds(in: element),
              rect.height >= 2, rect.height <= CaretGeometry.maxCaretHeight else { return nil }
        return CGRect(x: rect.minX, y: rect.minY, width: 0, height: rect.height)
    }

    /// VS Code / Cursor editor input: a one-line, always-empty proxy (`native-edit-context` since VS Code 1.10x,
    /// `inputarea` textarea before) placed on the caret's line. Its x is the line start, not the caret.
    private static func isMonacoInput(_ element: AXUIElement) -> Bool {
        let classes = (value(element, "AXDOMClassList") as? [String]) ?? []
        return classes.contains("native-edit-context") || classes.contains("inputarea")
    }

    /// `AXStaticText` descendants in document order (bounded: big documents are not walked).
    private static func staticTexts(under root: AXUIElement, limit: Int = 200) -> [(element: AXUIElement, text: String)] {
        var result: [(AXUIElement, String)] = []
        var visited = 0
        func walk(_ element: AXUIElement, depth: Int) {
            guard visited < limit, depth < 12 else { return }
            visited += 1
            if string(element, kAXRoleAttribute) == "AXStaticText" {
                result.append((element, string(element, kAXValueAttribute) ?? ""))
                return
            }
            guard let children = value(element, kAXChildrenAttribute) as? [AXUIElement] else { return }
            for child in children { walk(child, depth: depth + 1) }
        }
        walk(root, depth: 0)
        return visited < limit ? result : []
    }

    func rangeCaret(in element: AXUIElement, displays: [CGRect], frame: CGRect?) -> (CGRect, CaretMethod)? {
        guard let selection = Self.range(element, kAXSelectedTextRangeAttribute) else { return nil }
        let location = max(0, selection.location)
        let zero = Self.bounds(element, CFRange(location: location, length: 0))
            .flatMap { CaretGeometry.caret(fromQuartz: $0, displays: displays, element: frame) }
        // A neighbour character on the caret's line: the fallback when zero-length ranges are unsupported
        // (Terminal), and a cross-check — TextEdit on macOS 27 answers zero-length ranges one line too high, while
        // its character rects are right.
        let neighbour = neighbourCaret(in: element, location: location, displays: displays, frame: frame)
        switch (zero, neighbour) {
        case let (zero?, neighbour?):
            return CaretGeometry.agree(zero, neighbour) ? (zero, .boundsForRange) : (neighbour, .characterBounds)
        case let (zero?, nil): return (zero, .boundsForRange)
        case let (nil, neighbour?): return (neighbour, .characterBounds)
        case (nil, nil): return nil
        }
    }

    private func neighbourCaret(in element: AXUIElement, location: Int, displays: [CGRect], frame: CGRect?) -> CGRect? {
        if location > 0, !Self.isLineBreak(Self.string(element, CFRange(location: location - 1, length: 1))),
           let rect = Self.bounds(element, CFRange(location: location - 1, length: 1)), rect.width > 0,
           let caret = CaretGeometry.caret(fromQuartz: CaretGeometry.caret(afterCharacter: rect), displays: displays, element: frame) {
            return caret
        }
        if let count = Self.int(element, kAXNumberOfCharactersAttribute), location < count,
           !Self.isLineBreak(Self.string(element, CFRange(location: location, length: 1))),
           let rect = Self.bounds(element, CFRange(location: location, length: 1)), rect.width > 0,
           let caret = CaretGeometry.caret(fromQuartz: CaretGeometry.caret(beforeCharacter: rect), displays: displays, element: frame) {
            return caret
        }
        return nil
    }

    // MARK: - Electron / Chromium

    private func enableAccessibility(pid: pid_t, app: AXUIElement, kind: AppKind, options: Options) {
        apps.withLock { $0[pid]?.enabled = true }
        // Chromium: an AT reading the application's role switches on basic web accessibility.
        _ = Self.string(app, kAXRoleAttribute)
        // Electron (and harmless elsewhere: unsupported attributes are just refused).
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        if kind == .chromium, options.enhancedUserInterfaceForChromium {
            AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
        }
    }

    private func appInfo(pid: pid_t) -> AppInfo {
        if let cached = apps.withLock({ $0[pid] }) { return cached }
        let bundle = Self.bundleURL(pid: pid)
        let id = bundle.flatMap { Bundle(url: $0)?.bundleIdentifier }
        let info = AppInfo(bundleID: id, kind: Self.kind(bundleURL: bundle, bundleID: id))
        apps.withLock { $0[pid] = $0[pid] ?? info }
        return info
    }

    static func kind(bundleURL: URL?, bundleID: String?) -> AppKind {
        if bundleID?.hasPrefix("com.apple.") == true { return .apple }
        guard let frameworks = bundleURL?.appending(path: "Contents/Frameworks") else { return .other }
        let names = (try? FileManager.default.contentsOfDirectory(atPath: frameworks.path)) ?? []
        if names.contains("Electron Framework.framework") { return .electron }
        // Chrome, Edge, Brave, Arc, Vivaldi, Opera, Chromium, CEF apps: "<Name> Framework.framework" with Chromium helpers.
        let chromium = names.contains { name in
            name.hasSuffix("Framework.framework")
                && FileManager.default.fileExists(atPath: frameworks.appending(path: "\(name)/Helpers/chrome_crashpad_handler").path)
        } || names.contains("Chromium Embedded Framework.framework")
        return chromium ? .chromium : .other
    }

    private static func bundleURL(pid: pid_t) -> URL? {
        var buffer = [UInt8](repeating: 0, count: 4 * Int(MAXPATHLEN))
        let length = proc_pidpath(pid, &buffer, UInt32(buffer.count))
        guard length > 0 else { return nil }
        let path = String(decoding: buffer.prefix(Int(length)), as: UTF8.self)
        // …/Name.app/Contents/MacOS/Name → …/Name.app (outermost .app for helpers nested in frameworks)
        guard let range = path.range(of: ".app/") else { return nil }
        return URL(filePath: String(path[..<range.lowerBound]) + ".app")
    }

    // MARK: - Focus

    private func focusedElement(app: AXUIElement?, system: AXUIElement, timeout: Float) -> AXUIElement? {
        // The app's own answer is more reliable than the system-wide one for Chromium/Electron.
        let element = app.flatMap { Self.element($0, kAXFocusedUIElementAttribute) }
            ?? Self.element(system, kAXFocusedUIElementAttribute)
        if let element { AXUIElementSetMessagingTimeout(element, timeout) }
        return element
    }

    private static let textRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField", "AXSecureTextField"]

    /// Worth placing a caret at its leading edge: a text role, or another element with a text selection that is
    /// not a whole page or pane (Chromium reports a selection range on every web area).
    private static func isTextLike(_ element: AXUIElement) -> Bool {
        let role = string(element, kAXRoleAttribute) ?? ""
        if textRoles.contains(role) { return true }
        guard !["AXWebArea", "AXScrollArea", "AXWindow", "AXApplication"].contains(role),
              range(element, kAXSelectedTextRangeAttribute) != nil else { return false }
        return (frame(of: element)?.height ?? .infinity) <= CaretGeometry.maxCaretHeight * 3
    }

    // MARK: - AX helpers

    static func activeDisplays() -> [CGRect] {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else { return [] }
        var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
        guard CGGetActiveDisplayList(count, &ids, &count) == .success else { return [] }
        return ids.prefix(Int(count)).map(CGDisplayBounds)
    }

    private static func value(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
    }

    private static func parameterized(_ element: AXUIElement, _ name: String, _ parameter: CFTypeRef) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyParameterizedAttributeValue(element, name as CFString, parameter, &value) == .success ? value : nil
    }

    private static func element(_ element: AXUIElement, _ name: String) -> AXUIElement? {
        guard let value = value(element, name), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    private static func string(_ element: AXUIElement, _ name: String) -> String? {
        value(element, name) as? String
    }

    private static func int(_ element: AXUIElement, _ name: String) -> Int? {
        (value(element, name) as? NSNumber)?.intValue
    }

    private static func axValue(_ value: CFTypeRef?) -> AXValue? {
        guard let value, CFGetTypeID(value) == AXValueGetTypeID() else { return nil }
        return (value as! AXValue)
    }

    private static func range(_ element: AXUIElement, _ name: String) -> CFRange? {
        guard let value = axValue(value(element, name)), AXValueGetType(value) == .cfRange else { return nil }
        var range = CFRange()
        return AXValueGetValue(value, .cfRange, &range) ? range : nil
    }

    private static func rect(_ value: CFTypeRef) -> CGRect? {
        guard let value = axValue(value), AXValueGetType(value) == .cgRect else { return nil }
        var rect = CGRect.zero
        return AXValueGetValue(value, .cgRect, &rect) ? rect : nil
    }

    private static func bounds(_ element: AXUIElement, _ range: CFRange) -> CGRect? {
        var range = range
        guard let parameter = AXValueCreate(.cfRange, &range),
              let value = parameterized(element, kAXBoundsForRangeParameterizedAttribute, parameter) else { return nil }
        return rect(value)
    }

    private static func string(_ element: AXUIElement, _ range: CFRange) -> String? {
        var range = range
        guard let parameter = AXValueCreate(.cfRange, &range) else { return nil }
        return parameterized(element, kAXStringForRangeParameterizedAttribute, parameter) as? String
    }

    private static func isLineBreak(_ string: String?) -> Bool {
        guard let string else { return false }
        return string.unicodeScalars.contains { CharacterSet.newlines.contains($0) }
    }

    static func frame(of element: AXUIElement) -> CGRect? {
        guard let p = axValue(value(element, kAXPositionAttribute)), let s = axValue(value(element, kAXSizeAttribute)) else { return nil }
        var origin = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(p, .cgPoint, &origin), AXValueGetValue(s, .cgSize, &size) else { return nil }
        return CGRect(origin: origin, size: size)
    }
}
