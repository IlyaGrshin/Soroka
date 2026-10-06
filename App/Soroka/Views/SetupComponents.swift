import AppKit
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

    var body: some View {
        Label {
            Text(text)
        } icon: {
            Image(systemName: state.symbol).foregroundStyle(state.color)
        }
        .contentTransition(.symbolEffect(.replace))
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
                    Text("Выберите языки выше и нажмите «Скачать». Для разработки: модели из Tools/convert и `zsh Tools/install_dev_models.sh`.")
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
                Text("Установлено \(installed.count) из \(packs.count)\(total > 0 ? ", всего \(total.fileSize)" : "").")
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
