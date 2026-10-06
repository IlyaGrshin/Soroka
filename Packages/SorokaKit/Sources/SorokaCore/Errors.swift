import Foundation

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

/// What the UI shows (`localizedDescription`); `description` stays English for logs.
extension SorokaError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let s):
            String(localized: "Soroka не нашла нужную модель (\(s)). Скачайте модели в Настройках → Модели.", bundle: .module)
        case .invalidModel(let s):
            String(localized: "Файл модели повреждён или не подходит (\(s)). Скачайте модели ещё раз.", bundle: .module)
        case .audio(let s): String(localized: "Не удалось обработать звук (\(s)). Попробуйте ещё раз.", bundle: .module)
        case .permissionDenied(let s):
            String(localized: "Нет разрешения «\(Self.permissionName(s))». Включите Soroka в Системных настройках → Конфиденциальность и безопасность.",
                   bundle: .module, comment: "The argument is a System Settings privacy list, e.g. «Accessibility»")
        case .unsupported(let s): String(localized: "Эта функция не поддерживается (\(s)).", bundle: .module)
        }
    }

    /// System Settings names of the privacy lists, as macOS shows them in the UI language.
    private static func permissionName(_ s: String) -> String {
        switch s {
        case "Input Monitoring": String(localized: "Мониторинг ввода", bundle: .module, comment: "System Settings privacy list")
        case "Accessibility": String(localized: "Универсальный доступ", bundle: .module, comment: "System Settings privacy list")
        default: s
        }
    }
}
