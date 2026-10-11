#if DEBUG
import AppKit
import Observation
import SorokaInference
import SorokaMetrics
import SorokaRouter
import SwiftUI

// Soroka Dev only (not localized): developer settings → Модели and → Диагностика.

// MARK: - Модели

struct ModelSettings: View {
    @Environment(AppModel.self) private var model
    @State private var refresh = 0

    var body: some View {
        Form {
            LanguagePacksSection(showsManagement: true)
            ModelPreparationSection(dictationWorks: model.dictationWorks)
            ModelPacksSection(refreshID: refresh)
            PackUpdateDevSection()
            Section {
                ModelsLocationRow()
                Button("Проверить снова" as String, systemImage: "arrow.clockwise") {
                    refresh += 1
                    model.refreshSetup()
                }
            } header: {
                Text(verbatim: "Расположение")
            } footer: {
                Text(verbatim: "Для разработки путь можно переопределить переменной окружения SOROKA_MODELS.")
            }
        }
        .formStyle(.grouped)
    }
}

/// Installed model files with their sizes (computed off the main thread) and an empty state.
struct ModelPacksSection: View {
    @State private var packs = ModelPackFiles.all()
    @State private var sizes: [String: Int64] = [:]
    var showsMissing = true
    /// Change to re-scan the models folder.
    var refreshID = 0

    var body: some View {
        let installed = packs.filter(\.isInstalled)
        Section {
            if installed.isEmpty {
                ContentUnavailableView {
                    Label("Модели не установлены" as String, systemImage: "shippingbox")
                } description: {
                    Text(verbatim: "Выберите языки выше и нажмите «Скачать». Для разработки установите модели из Tools/convert командой zsh Tools/install_dev_models.sh.")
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
                        Text(verbatim: "не установлена").foregroundStyle(.tertiary)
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
            Text(verbatim: "Файлы моделей")
        } footer: {
            if !installed.isEmpty {
                let total = installed.compactMap { sizes[$0.id] }.reduce(0, +)
                Text(verbatim: total > 0 ? "Установлено \(installed.count) из \(packs.count), всего \(total.fileSize)."
                     : "Установлено \(installed.count) из \(packs.count).")
                    .numericValue(total.fileSize + "\(installed.count)")
            }
        }
        .task(id: refreshID) {
            packs = ModelPackFiles.all()
            await measure()
        }
        .onChange(of: ModelDelivery.shared.installed) {
            packs = ModelPackFiles.all()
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

/// An installable model, as found by `ModelLocator`.
struct ModelPackFiles: Identifiable, Sendable {
    let id: String
    let name: String
    let purpose: String
    /// Files/directories that make up the installed model (empty = not installed).
    let urls: [URL]

    var isInstalled: Bool { !urls.isEmpty }

    /// All models the app knows about, installed or not.
    static func all() -> [Self] {
        let rnnt = ModelLocator.gigaAMRNNT().map { [$0, ModelLocator.gigaAMRNNTFused] } ?? []
        let nemotron = [ModelLocator.nemotronDiarizationStep(),
                        ModelLocator.nemotronOfflineDiarization().map { $0.appending(path: ModelLocator.nemotronOfflineFile) }]
            .compactMap(\.self)
        return [
            Self(id: "gigaam-rnnt", name: "GigaAM v3 RNN-T", purpose: "Русский: диктовка, субтитры, звонки",
                 urls: rnnt.filter { FileManager.default.fileExists(atPath: $0.path) }),
            Self(id: "parakeet-unified", name: "Parakeet Unified EN", purpose: "Английский: диктовка, субтитры, звонки",
                 urls: ModelLocator.parakeetUnified().map { ParakeetEngine.Assets.resolve($0.url).all } ?? []),
            Self(id: "nemotron-diar", name: "Nemotron 3 Diarization", purpose: "Собеседники в субтитрах и после звонка",
                 urls: nemotron),
            Self(id: "silero", name: "Silero VAD", purpose: "Определение речи и пауз",
                 urls: ModelLocator.sileroVAD().map { [$0] } ?? []),
            Self(id: "smart-turn", name: "Smart Turn v3.2", purpose: "Смысловой конец фразы",
                 urls: ModelLocator.smartTurn().map { [$0] } ?? []),
        ]
    }

    /// Size on disk (follows the development symlinks). Walks the files — call off the main thread.
    func sizeOnDisk() -> Int64 {
        urls.reduce(0) { $0 + Self.size(of: $1.resolvingSymlinksInPath()) }
    }

    static func size(of url: URL) -> Int64 {
        let keys: [URLResourceKey] = [.totalFileAllocatedSizeKey, .isRegularFileKey]
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else { return 0 }
        guard isDirectory.boolValue else {
            return Int64((try? url.resourceValues(forKeys: Set(keys)).totalFileAllocatedSize) ?? 0)
        }
        var total: Int64 = 0
        let files = FileManager.default.enumerator(at: url, includingPropertiesForKeys: keys)
        while let file = files?.nextObject() as? URL {
            guard let values = try? file.resourceValues(forKeys: Set(keys)), values.isRegularFile == true else { continue }
            total += Int64(values.totalFileAllocatedSize ?? 0)
        }
        return total
    }
}

/// Models folder with a Finder button.
struct ModelsLocationRow: View {
    var body: some View {
        LabeledContent("Папка" as String) {
            Text(ModelLocator.modelsDirectory.path(percentEncoded: false))
                .lineLimit(1).truncationMode(.middle)
                .textSelection(.enabled)
                .foregroundStyle(.secondary)
        }
        Button("Показать в Finder" as String, systemImage: "folder") { Finder.reveal(ModelLocator.modelsDirectory) }
    }
}

enum Finder {
    /// Opens `url` in Finder, creating it first if needed so the button always does something.
    @MainActor static func reveal(_ url: URL) {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }
}

// MARK: - Диагностика

/// Active model per task from the routing table under the current conditions (power, heat, memory).
struct RoutingSection: View {
    private let status = RoutingStatus.shared

    var body: some View {
        Section {
            LabeledContent("Условия" as String, value: status.conditionsText)
            ForEach(status.routes) { item in
                LabeledContent(item.task.title + (item.language == .auto ? "" : " · " + item.language.rawValue.uppercased())) {
                    Text(verbatim: item.route?.label ?? "не установлена")
                        .foregroundStyle(item.route == nil ? .secondary : .primary)
                        .help(item.route?.evidence?.summary ?? "")
                }
            }
        } header: {
            Text(verbatim: "Маршрутизация моделей")
        } footer: {
            Text(verbatim: "Для каждой задачи Soroka берёт модель из таблицы замеров (routing.json): самую быструю из тех, чей WER хуже лучшего не более чем на 0,5\u{00A0}п.\u{00A0}п. На батарее, при перегреве или нехватке памяти действует отдельный столбец таблицы. Модель диктовки меняется только между диктовками.")
        }
    }
}

/// Conditions and active routes for the developer settings → Диагностика (updated as the conditions change).
@MainActor @Observable
final class RoutingStatus {
    static let shared = RoutingStatus()

    private(set) var conditions: Set<RouteCondition> = []
    private(set) var machine = RuntimeConditions()

    private init() {
        Task { [weak self] in
            for await conditions in Routing.monitor.updates() {
                self?.conditions = conditions
                self?.machine = Routing.monitor.snapshot
            }
        }
    }

    var conditionsText: String {
        let active = RouteCondition.priority.filter(conditions.contains)
        return active.isEmpty ? RouteCondition.normal.title : active.map(\.title).joined(separator: ", ")
    }

    struct Row: Identifiable {
        let task: RouteTask
        let language: RouteLanguage
        let route: Route?
        var id: String { "\(task.rawValue)/\(language.rawValue)" }
    }

    var routes: [Row] {
        Routing.router.activeRoutes(conditions: conditions).map { Row(task: $0.task, language: $0.language, route: $0.route) }
    }
}

/// Local-only latency metrics (P50/P95) for the current session, against the perf budgets.
struct DiagnosticsSettings: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section {
                LabeledContent("Модель диктовки" as String, value: model.modelDescription)
                LabeledContent("Последняя диктовка" as String) {
                    if let ms = model.lastLatencyMs {
                        Text(ms.millisecondsText).numericValue(Int(ms))
                    } else {
                        Text(verbatim: "—")
                    }
                }
            } header: {
                Text(verbatim: "Распознавание")
            }
            RoutingSection()
            Section {
                if model.metrics.isEmpty {
                    ContentUnavailableView("Замеров пока нет" as String, systemImage: "gauge.with.dots.needle.0percent",
                                           description: Text(verbatim: "Продиктуйте что-нибудь, и здесь появятся задержки каждого этапа."))
                }
                ForEach(model.metrics.keys.map(MetricKey.init).sorted(), id: \.self) { key in
                    if let summary = model.metrics[key.raw] { MetricRow(key: key, summary: summary) }
                }
                if !model.metrics.isEmpty {
                    HStack {
                        Spacer()
                        Button("Скопировать" as String) { PerfSnapshotSharing.copy() }
                        Button("Экспортировать…" as String) { PerfSnapshotSharing.export() }
                    }
                }
            } header: {
                Text(verbatim: "Задержки за этот запуск")
            } footer: {
                Text(verbatim: "P50: медиана, P95: 95-й перцентиль. Красным отмечены значения выше бюджета. Замеры остаются на этом Mac: экспорт сохраняет только числа, без текста и звука.")
            }
            DevToolsSettingsSection()
        }
        .formStyle(.grouped)
        .onAppear { model.metrics = PerfRecorder.shared.snapshot() }
    }
}

struct MetricRow: View {
    let key: MetricKey
    let summary: LatencyHistogram.Summary

    private var budget: Budget? { Metric(rawValue: key.raw).flatMap { PerfBudgets.all[$0] } }

    var body: some View {
        LabeledContent {
            switch key.unit {
            case .share:
                let percent = Double(summary.hits) / Double(max(summary.count, 1))
                Text(verbatim: "\(summary.hits) из \(summary.count) · \(percent.formatted(.percent.precision(.fractionLength(0))))")
                    .numericValue(summary.hits)
            case .events:
                Text(summary.count.formatted()).numericValue(summary.count)
            default:
                HStack(spacing: 12) {
                    value("P50", summary.p50, over: budget.map { summary.p50 > $0.p50 } ?? false)
                    value("P95", summary.p95, over: budget.map { summary.p95 > $0.p95 } ?? false)
                }
            }
        } label: {
            Text(MetricLabels.title(key))
            if let variant = key.variant { Text(verbatim: variant).lineLimit(1).truncationMode(.middle) }
            if key.unit != .events {
                Text(verbatim: budget.map { "n = \(summary.count) · бюджет P95 \(format($0.p95, digits: 0))" } ?? "n = \(summary.count)")
                    .numericValue(summary.count)
            }
        }
        .help(key.raw)
    }

    private func value(_ name: String, _ v: Double, over: Bool) -> some View {
        HStack(spacing: 4) {
            Text(name).foregroundStyle(.secondary)
            Text(format(v, digits: key.unit == .count ? 0 : 1))
                .foregroundStyle(over ? .red : .primary)
                .numericValue((v * 10).rounded())
        }
    }

    /// In the UI language: «12,5 мс», «1,2 с», «38,0×» (a factor), a plain number for counts.
    private func format(_ v: Double, digits: Int) -> String {
        let number = FloatingPointFormatStyle<Double>.number.precision(.fractionLength(digits))
        let style = Measurement<UnitDuration>.FormatStyle(width: .abbreviated, usage: .asProvided, numberFormatStyle: number)
        return switch key.unit {
        case .milliseconds: Measurement(value: v, unit: UnitDuration.milliseconds).formatted(style)
        case .seconds: Measurement(value: v, unit: UnitDuration.seconds).formatted(style)
        case .ratio: v.formatted(number) + "×"
        case .count, .share, .events: v.formatted(number)
        }
    }
}

#Preview("Модели") {
    Form { ModelPacksSection(); Section { ModelsLocationRow() } }
        .formStyle(.grouped)
        .frame(width: 560, height: 520)
}

#Preview("Диагностика") {
    DiagnosticsSettings()
        .environment(AppModel(autoStart: false))
        .frame(width: 600, height: 500)
}
#endif
