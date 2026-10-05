import SwiftUI

struct PermissionsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            row("Микрофон", granted: model.micGranted, action: nil)
            row("Мониторинг ввода (клавиша Fn)", granted: model.inputMonitoringGranted, action: model.requestInputMonitoring)
            row("Универсальный доступ (вставка текста)", granted: model.accessibilityGranted, action: model.requestAccessibility)
            Text("В Системных настройках → Клавиатура выберите «Нажатие 🌐: Ничего не делать».")
                .font(.caption).foregroundStyle(.secondary)
            Button("Проверить снова") { Task { await model.start() } }
        }
    }

    private func row(_ title: String, granted: Bool, action: (() -> Void)?) -> some View {
        HStack {
            Image(systemName: granted ? "checkmark.circle.fill" : "circle")
                .foregroundStyle(granted ? .green : .secondary)
            Text(title)
            Spacer()
            if !granted, let action { Button("Разрешить", action: action).controlSize(.small) }
        }
    }
}
