import SwiftUI

struct MenuBarView: View {
    @Environment(AppModel.self) private var model
    @Environment(CallController.self) private var calls
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Soroka").font(.headline)
                Spacer()
                StatusBadge(phase: model.phase)
            }
            if model.phase == .needsSetup {
                PermissionsView()
            } else {
                Text("Удерживайте Fn и говорите").foregroundStyle(.secondary)
                if !model.lastText.isEmpty {
                    Text(model.lastText)
                        .lineLimit(4)
                        .textSelection(.enabled)
                    if let ms = model.lastLatencyMs {
                        Text("Отпускание Fn → текст: \(ms, format: .number.precision(.fractionLength(0))) мс")
                            .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                    }
                }
                Toggle("Убирать «эээ» и паразиты", isOn: $model.removeFillers)
            }
            Divider()
            CallSection()
            Divider()
            HStack {
                Button("Открыть Soroka") { openWindow(id: "main") }
                Spacer()
                Button("Выйти") { NSApplication.shared.terminate(nil) }
            }
        }
        .padding(14)
        .frame(width: 320)
    }
}

struct StatusBadge: View {
    let phase: AppModel.Phase

    var body: some View {
        Text(label)
            .font(.caption.weight(.medium))
            .padding(.horizontal, 8).padding(.vertical, 2)
            .background(color.opacity(0.15), in: Capsule())
            .foregroundStyle(color)
    }

    private var label: String {
        switch phase {
        case .starting: "Запуск"
        case .needsSetup: "Нужны разрешения"
        case .ready: "Готово"
        case .listening: "Слушаю"
        case .processing: "Распознаю"
        case .failed: "Ошибка"
        }
    }

    private var color: Color {
        switch phase {
        case .ready: .green
        case .listening: .red
        case .processing: .orange
        case .failed, .needsSetup: .yellow
        case .starting: .secondary
        }
    }
}

/// Call recording controls in the menu bar window.
struct CallSection: View {
    @Environment(CallController.self) private var calls

    var body: some View {
        @Bindable var calls = calls
        VStack(alignment: .leading, spacing: 6) {
            switch calls.phase {
            case .idle, .failed:
                if let call = calls.detected {
                    Button("Записать звонок (\(NSRunningApplication(processIdentifier: call.pid)?.localizedName ?? call.bundleID))") {
                        Task { await calls.start(call) }
                    }
                } else {
                    Text("Звонок не обнаружен").foregroundStyle(.secondary)
                }
                if case .failed(let message) = calls.phase { Text(message).font(.caption).foregroundStyle(.red).lineLimit(3) }
            case .recording(let app):
                HStack {
                    Image(systemName: "record.circle").foregroundStyle(.red)
                    Text("Запись: \(app)")
                    Spacer()
                    Button("Стоп") { Task { await calls.stop() } }
                }
            case .processing:
                HStack { ProgressView().controlSize(.small); Text("Обработка звонка…") }
            }
            Toggle("Субтитры (EN)", isOn: $calls.captionsEnabled)
            Toggle("Записывать звонки автоматически", isOn: $calls.autoStart)
        }
    }
}
