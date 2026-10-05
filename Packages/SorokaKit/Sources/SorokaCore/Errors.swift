public enum SorokaError: Error, Sendable, CustomStringConvertible {
    case modelNotFound(String)
    case invalidModel(String)
    case audio(String)
    case permissionDenied(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .modelNotFound(let s): "Model not found: \(s)"
        case .invalidModel(let s): "Invalid model: \(s)"
        case .audio(let s): "Audio error: \(s)"
        case .permissionDenied(let s): "Permission denied: \(s)"
        case .unsupported(let s): "Unsupported: \(s)"
        }
    }
}
