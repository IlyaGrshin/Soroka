import AppKit
import SorokaInput
import SwiftUI

/// Granted / missing / optional status, shown in onboarding and Settings.
enum SetupState {
    case done, missing, optional, unknown

    var symbol: String {
        switch self {
        case .done: "checkmark.circle.fill"
        case .missing: "exclamationmark.circle.fill"
        case .optional: "circle.dashed"
        case .unknown: "questionmark.circle"
        }
    }

    var color: Color {
        switch self {
        case .done: .green
        case .missing: .orange
        case .optional, .unknown: .secondary
        }
    }
}

struct SetupStatusLabel: View {
    let state: SetupState
    let text: String
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// `text` is shown as is: pass an already localized string.
    init(state: SetupState, text: String) {
        self.state = state
        self.text = text
    }

    init(state: SetupState, localized: LocalizedStringResource) {
        self.init(state: state, text: String(localized: localized))
    }

    var body: some View {
        Label {
            Text(text)
        } icon: {
            Image(systemName: state.symbol).foregroundStyle(state.color)
                // A permission granted in System Settings: the checkmark lands with a small bounce.
                .symbolEffect(.bounce, value: !reduceMotion && state == .done)
        }
        .contentTransition(.symbolEffect(.replace))
        .animation(reduceMotion ? .easeOut(duration: 0.2) : .smooth(duration: 0.3), value: state)
    }
}

/// The dictation key picker and, for Fn, its Input Monitoring permission and the 🌐 key setting.
/// Shared by onboarding and Settings → Диктовка.
struct DictationKeySections: View {
    @Environment(AppModel.self) private var model
    @Binding var fnKeyConfirmed: Bool

    var body: some View {
        @Bindable var model = model
        Section {
            Picker("Клавиша диктовки", selection: $model.dictationKey) {
                ForEach(DictationKey.allCases) { Text($0.title).tag($0) }
            }
            let key = model.dictationKey.name.prefix(1).uppercased() + model.dictationKey.name.dropFirst()
            LabeledContent("Удерживайте \(model.dictationKey.name)",
                           value: String(localized: "диктовка", comment: "What holding the dictation key does"))
            LabeledContent(String(localized: "\(key) + другая клавиша", comment: "Dictation key chord, e.g. «Fn + another key»"),
                           value: String(localized: "отмена", comment: "What the dictation key chord does"))
        } header: {
            Text("Клавиша")
        } footer: {
            Text(model.dictationKey.detail)
        }
        if model.dictationKey.needsInputMonitoring {
            Section {
                LabeledContent("Мониторинг ввода") {
                    SetupStatusLabel(state: model.inputMonitoringGranted ? .done : .missing,
                                     localized: model.inputMonitoringGranted ? "Разрешено" : "Не разрешено")
                }
                if !model.inputMonitoringGranted {
                    Button("Разрешить…") { model.requestInputMonitoring() }
                    Button("Открыть Системные настройки") { SystemSettingsPane.inputMonitoring.open() }
                }
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    Text(PermissionCopy.inputMonitoring)
                    if !model.inputMonitoringGranted {
                        HStack {
                            Text("Если вы включили Soroka в списке, а статус не изменился, перезапустите Soroka.")
                            Spacer()
                            Button("Перезапустить") { model.relaunch() }.controlSize(.small)
                        }
                    }
                }
            }
            Section {
                LabeledContent("Нажатие клавиши 🌐") {
                    SetupStatusLabel(state: model.fnKeyDoesNothing ? .done : .missing,
                                     localized: model.fnKeyDoesNothing ? "Действие не требуется" : "Нужно «действие не требуется»")
                }
                if !model.fnKeyDoesNothing {
                    Button("Открыть настройки клавиатуры") { SystemSettingsPane.keyboard.open() }
                    // macOS 27 drops the preference key for "Do Nothing", so it can't always be read back.
                    if Permissions.fnKeyUsage == nil {
                        Button("«Действие не требуется» уже выбрано") { fnKeyConfirmed = true; model.refreshSetup() }
                    }
                }
            } footer: {
                Text("Иначе при удержании Fn macOS откроет эмодзи, сменит язык или включит свою диктовку. Откройте **Клавиатура** и в пункте «Нажатие клавиши 🌐» (или «Нажатие клавиши Fn») выберите «действие не требуется».")
            }
        }
    }
}

/// Installed model packs with their sizes (computed off the main thread) and an empty state.
struct ModelPacksSection: View {
    @State private var packs = ModelPack.all()
    @State private var sizes: [String: Int64] = [:]
    var showsMissing = true
    /// Change to re-scan the models folder.
    var refreshID = 0

    var body: some View {
        let installed = packs.filter(\.isInstalled)
        Section {
            if installed.isEmpty {
                ContentUnavailableView {
                    Label("Модели не установлены", systemImage: "shippingbox")
                } description: {
                    Text("Выберите языки выше и нажмите «Скачать». Для разработки установите модели из Tools/convert командой `zsh Tools/install_dev_models.sh`.")
                }
            }
            ForEach(showsMissing ? packs : installed) { pack in
                LabeledContent {
                    if pack.isInstalled {
                        if let size = sizes[pack.id] {
                            Text(size.fileSize).numericValue(size.fileSize)
                        } else {
                            ProgressView().controlSize(.small)
                        }
                    } else {
                        Text("не установлена").foregroundStyle(.tertiary)
                    }
                } label: {
                    Label {
                        Text(pack.name)
                        Text(pack.purpose)
                    } icon: {
                        Image(systemName: pack.isInstalled ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(pack.isInstalled ? .green : .secondary)
                    }
                }
            }
        } header: {
            Text("Файлы моделей")
        } footer: {
            if !installed.isEmpty {
                let total = installed.compactMap { sizes[$0.id] }.reduce(0, +)
                Text(total > 0 ? "Установлено \(installed.count) из \(packs.count), всего \(total.fileSize)."
                     : "Установлено \(installed.count) из \(packs.count).")
                    .numericValue(total.fileSize + "\(installed.count)")
            }
        }
        .task(id: refreshID) {
            packs = ModelPack.all()
            await measure()
        }
        .onChange(of: ModelDelivery.shared.installed) {
            packs = ModelPack.all()
            Task { await measure() }
        }
    }

    private func measure() async {
        let packs = packs
        let measured = await Task.detached(priority: .utility) {
            Dictionary(uniqueKeysWithValues: packs.filter(\.isInstalled).map { ($0.id, $0.sizeOnDisk()) })
        }.value
        sizes = measured
    }
}

/// Models folder with a Finder button.
struct ModelsLocationRow: View {
    var body: some View {
        LabeledContent("Папка") {
            Text(ModelLocator.modelsDirectory.path(percentEncoded: false))
                .lineLimit(1).truncationMode(.middle)
                .textSelection(.enabled)
                .foregroundStyle(.secondary)
        }
        Button("Показать в Finder", systemImage: "folder") { Finder.reveal(ModelLocator.modelsDirectory) }
    }
}

enum Finder {
    /// Opens `url` in Finder, creating it first if needed so the button always does something.
    @MainActor static func reveal(_ url: URL) {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }
}

#Preview("Модели") {
    Form { ModelPacksSection(); Section { ModelsLocationRow() } }
        .formStyle(.grouped)
        .frame(width: 560, height: 520)
}
