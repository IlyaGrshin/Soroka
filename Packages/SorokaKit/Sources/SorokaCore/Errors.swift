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
        case .modelNotFound(let s): "Soroka не нашла нужную модель (\(s)). Скачайте модели в Настройках → Модели."
        case .invalidModel(let s): "Файл модели повреждён или не подходит (\(s)). Скачайте модели ещё раз."
        case .audio(let s): "Не удалось обработать звук (\(s)). Попробуйте ещё раз."
        case .permissionDenied(let s):
            "Нет разрешения «\(Self.permissionName(s))». Включите Soroka в Системных настройках → Конфиденциальность и безопасность."
        case .unsupported(let s): "Эта функция не поддерживается (\(s))."
        }
    }

    private static func permissionName(_ s: String) -> String {
        switch s {
        case "Input Monitoring": "Мониторинг ввода"
        case "Accessibility": "Универсальный доступ"
        default: s
        }
    }
}
