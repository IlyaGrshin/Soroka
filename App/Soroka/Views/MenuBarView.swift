import SwiftUI

struct MenuBarView: View {
    @Environment(AppModel.self) private var model
    @Environment(CallController.self) private var calls
    @Environment(\.openWindow) private var openWindow
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Soroka").font(.headline)
                Spacer()
                StatusBadge(phase: model.phase)
            }
            if model.phase == .needsSetup {
                SetupSummary()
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
            }
            Divider()
            CallSection()
            Divider()
            HStack {
                Button("Открыть Soroka") { openWindow(id: "main"); NSApp.activate() }
                Button("Настройки…") { openSettings(); NSApp.activate() }
                    .keyboardShortcut(",")
                Spacer()
                Button("Выйти", systemImage: "power") { NSApplication.shared.terminate(nil) }
                    .labelStyle(.iconOnly)
                    .help("Выйти из Soroka")
            }
        }
        .padding(14)
        .frame(width: 320)
    }
}

/// Compact list of what is missing, with a button back into onboarding.
struct SetupSummary: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(missing, id: \.self) { item in
                SetupStatusLabel(state: .missing, text: item)
            }
            Button("Продолжить настройку…") {
                openWindow(id: "onboarding")
                NSApp.activate()
            }
        }
        .onAppear { model.refreshPermissions() }
    }

    private var missing: [String] {
        var items: [String] = []
        if !model.micGranted { items.append("Микрофон") }
        if !model.inputMonitoringGranted { items.append("Мониторинг ввода (Fn)") }
        if !model.accessibilityGranted { items.append("Универсальный доступ") }
        if !model.hasDictationModel { items.append("Модели не установлены") }
        return items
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
        case .needsSetup: "Нужна настройка"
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
            Toggle("Субтитры", isOn: CaptionsSetting.binding(calls))
            Toggle("Записывать звонки автоматически", isOn: $calls.autoStart)
        }
    }
}

#Preview {
    MenuBarView()
        .environment(AppModel(autoStart: false))
        .environment(CallController())
}
