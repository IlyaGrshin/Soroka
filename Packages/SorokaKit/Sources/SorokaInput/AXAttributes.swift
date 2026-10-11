import ApplicationServices
import Foundation

/// Typed reads of Accessibility attributes (synchronous IPC to the element's app). Every read is nil on any AX
/// error and on a value of another type.
extension AXUIElement {
    func attribute(_ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(self, name as CFString, &value) == .success ? value : nil
    }

    func parameterizedAttribute(_ name: String, _ parameter: CFTypeRef) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyParameterizedAttributeValue(self, name as CFString, parameter, &value) == .success ? value : nil
    }

    func elementAttribute(_ name: String) -> AXUIElement? {
        guard let value = attribute(name), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    func stringAttribute(_ name: String) -> String? {
        attribute(name) as? String
    }

    func intAttribute(_ name: String) -> Int? {
        (attribute(name) as? NSNumber)?.intValue
    }

    /// A `CFRange` attribute (`kAXSelectedTextRange`), UTF-16 units.
    func rangeAttribute(_ name: String) -> CFRange? {
        guard let value = AXValue.cast(attribute(name)), AXValueGetType(value) == .cfRange else { return nil }
        var range = CFRange()
        return AXValueGetValue(value, .cfRange, &range) ? range : nil
    }

    /// `kAXStringForRange` (UTF-16 units), as the app returns it (it may be shorter than asked).
    func string(for range: CFRange) -> String? {
        var range = range
        guard let parameter = AXValueCreate(.cfRange, &range) else { return nil }
        return parameterizedAttribute(kAXStringForRangeParameterizedAttribute, parameter) as? String
    }

    /// `kAXBoundsForRange` (UTF-16 units), in Quartz screen coordinates.
    func bounds(for range: CFRange) -> CGRect? {
        var range = range
        guard let parameter = AXValueCreate(.cfRange, &range),
              let value = parameterizedAttribute(kAXBoundsForRangeParameterizedAttribute, parameter) else { return nil }
        return AXValue.rect(value)
    }

    /// Position and size, in Quartz screen coordinates.
    var frame: CGRect? {
        guard let p = AXValue.cast(attribute(kAXPositionAttribute)), let s = AXValue.cast(attribute(kAXSizeAttribute)) else { return nil }
        var origin = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(p, .cgPoint, &origin), AXValueGetValue(s, .cgSize, &size) else { return nil }
        return CGRect(origin: origin, size: size)
    }
}

extension AXValue {
    /// `value` if it is an `AXValue`.
    static func cast(_ value: CFTypeRef?) -> AXValue? {
        guard let value, CFGetTypeID(value) == AXValueGetTypeID() else { return nil }
        return (value as! AXValue)
    }

    /// The `CGRect` in `value`, if it is an `AXValue` holding one.
    static func rect(_ value: CFTypeRef) -> CGRect? {
        guard let value = cast(value), AXValueGetType(value) == .cgRect else { return nil }
        var rect = CGRect.zero
        return AXValueGetValue(value, .cgRect, &rect) ? rect : nil
    }
}
