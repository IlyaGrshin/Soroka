import Foundation

/// A failure as a code without any message: a Swift enum's type and case (`SorokaError.audio`), otherwise the NSError
/// domain and code (`NSURLErrorDomain.-1009`, `Swift.CancellationError.1`). Associated values, descriptions and
/// `userInfo` are never read, so paths, file names or recognized text can't leak into metrics.
public enum ErrorCode {
    /// At most this many characters; anything outside `[A-Za-z0-9_.-]` becomes `_`.
    static let maxLength = 80

    public static func of(_ error: any Error) -> String {
        let mirror = Mirror(reflecting: error)
        if mirror.displayStyle == .enum {
            let dynamicType = Swift.type(of: error)
            let type = String(describing: dynamicType)
            // A case with a payload is the mirror's only child, labelled with the case name. A case without one has no
            // children; its name is what `String(describing:)` prints only when the type has no custom description.
            let custom = dynamicType is any CustomStringConvertible.Type || dynamicType is any CustomDebugStringConvertible.Type
            let name = mirror.children.first?.label ?? (custom ? nil : "\(error)")
            if let name, isIdentifier(name) { return sanitize("\(type).\(name)") }
            return sanitize(type)
        }
        let ns = error as NSError
        return sanitize("\(ns.domain).\(ns.code)")
    }

    static func isIdentifier(_ s: String) -> Bool {
        !s.isEmpty && s.count <= 48 && s.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_") }
    }

    static func sanitize(_ s: String) -> String {
        String(String(s.map { $0.isASCII && ($0.isLetter || $0.isNumber || "_.-".contains($0)) ? $0 : "_" }).prefix(maxLength))
    }
}
