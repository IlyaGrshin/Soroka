#if DEBUG
import SorokaInference // previews only
#endif
import SorokaCore
import SwiftUI

// MARK: - Model preparation

/// «осталось ≈ 40 с» or «дольше обычного, продолжаю…». Animates only when the rounded text changes.
struct PreparationETAText: View {
    let remaining: Double
    let overdue: Bool

    var body: some View {
        let text = overdue ? String(localized: "дольше обычного, продолжаю…", comment: "Time left for a slow preparation")
            : String(localized: "осталось \(ApproxDuration.text(remaining))", comment: "Time left, e.g. «≈ 40 s left»")
        Text(text)
            .monospacedDigit()
            .contentTransition(.numericText(countsDown: true))
            .animation(.snappy, value: text)
    }
}

#if DEBUG
/// Per-model rows and the overall bar (developer settings → Модели, not localized). Shows nothing when no model
/// took noticeable time to prepare.
struct ModelPreparationSection: View {
    var preparation = ModelPreparation.shared
    /// Dictation already runs (CPU bridge) while the Neural Engine models are being prepared.
    var dictationWorks = false

    var body: some View {
        let rows = preparation.rows
        if !rows.isEmpty {
            Section {
                if let summary = preparation.summary {
                    ModelPreparationOverall(summary: summary, dictationWorks: dictationWorks)
                } else {
                    SetupStatusLabel(state: .done, text: rows.contains { if case .failed = $0.state { true } else { false } }
                                     ? "Подготовка завершена с ошибками" : "Модели готовы")
                }
                ForEach(rows) { row in
                    ModelPreparationRowView(row: row, now: preparation.now)
                }
            } header: {
                Text(verbatim: "Подготовка для этого Mac")
            } footer: {
                Text(verbatim: "Это происходит один раз после установки моделей или обновления macOS: Core ML и Neural Engine собирают модели под этот Mac. Время указано примерно. Потом модели загружаются за доли секунды.")
            }
        }
    }
}

/// Overall progress weighted by the estimates, with the time left.
struct ModelPreparationOverall: View {
    let summary: ModelPreparation.Summary
    var dictationWorks = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ProgressView(value: summary.fraction)
                .progressViewStyle(.linear)
                .animation(.smooth, value: summary.fraction)
            HStack(alignment: .firstTextBaseline) {
                Text(verbatim: "Готово \(summary.readyCount) из \(summary.total)")
                    .contentTransition(.numericText())
                Spacer()
                PreparationETAText(remaining: summary.remaining, overdue: summary.overdue)
            }
            .font(.callout)
            .foregroundStyle(.secondary)
            .monospacedDigit()
            .animation(.snappy, value: summary.readyCount)
            if dictationWorks {
                SetupStatusLabel(state: .done, text: "Диктовка уже работает: пока на CPU, потом быстрее")
                    .font(.callout)
            }
        }
        .padding(.vertical, 2)
    }
}

/// One model: name, state, elapsed and its own estimate.
struct ModelPreparationRowView: View {
    let row: ModelPreparation.Row
    let now: Date

    var body: some View {
        LabeledContent {
            HStack(spacing: 6) {
                Text(detail)
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .animation(.snappy, value: detail)
                    .foregroundStyle(.secondary)
                stateIcon
            }
        } label: {
            Label {
                Text(row.family.title)
                Text(subtitle)
            } icon: {
                Image(systemName: row.family.symbol).foregroundStyle(.tint)
            }
        }
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var stateIcon: some View {
        switch row.state {
        case .waiting: Image(systemName: "clock").foregroundStyle(.secondary)
        case .preparing, .bridged: ProgressView().controlSize(.small)
        case .ready: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case .failed: Image(systemName: "exclamationmark.circle.fill").foregroundStyle(.orange)
        }
    }

    private var subtitle: String {
        switch row.state {
        case .waiting: "В очереди"
        case .preparing: row.unit == "neuralEngine" ? "Собираю для Neural Engine…" : "Собираю для этого Mac…"
        case .bridged: "Уже работает на CPU, Neural Engine готовится"
        case .ready: "Готово"
        case .failed(let message): "Не удалось: \(message)"
        }
    }

    private var detail: String {
        switch row.state {
        case .waiting:
            return ApproxDuration.text(row.estimate)
        case .preparing, .bridged:
            let elapsed = ApproxDuration.elapsed(row.elapsed(at: now) ?? 0)
            if row.isOverdue(at: now) { return "\(elapsed) · дольше обычного, продолжаю…" }
            return "\(elapsed) · осталось \(ApproxDuration.text(row.remaining(at: now) ?? 0))"
        case .ready(let seconds):
            return "за \(ApproxDuration.spent(seconds))"
        case .failed:
            return ""
        }
    }
}
#endif

// MARK: - Setup (first run)

/// Bar, stage and time left; «Диктовка готова» with the background line once dictation works.
struct SetupProgressContent: View {
    let reading: SetupReading

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if reading.isWaiting {
                ProgressView(value: min(max(reading.fraction, 0), 1))
                    .progressViewStyle(.linear)
                    .tint(reading.failed ? .orange : nil)
                    .animation(.smooth, value: reading.fraction)
                HStack(alignment: .firstTextBaseline) {
                    Text(reading.stage.text)
                        .fixedSize(horizontal: false, vertical: true)
                        .contentTransition(.numericText())
                        .animation(.snappy, value: reading.stage.text)
                    Spacer(minLength: 8)
                    if !reading.overdue { SetupETAText(reading: reading) }
                }
                .font(.callout)
                .foregroundStyle(.secondary)
                .monospacedDigit()
                if reading.overdue {
                    // The long phrase gets its own line instead of squeezing the stage.
                    Text("Дольше обычного, продолжаю…", comment: "Model preparation is past its estimate (own line in the menu)")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                if case .dictationFailed(let message) = reading.stage {
                    SetupStatusLabel(state: .missing, text: message).font(.callout).lineLimit(3)
                }
            } else {
                SetupStatusLabel(state: reading.stage == .ready ? .done : .missing, text: reading.stage.text)
                if let background = reading.background {
                    BackgroundPreparationLine(background: background)
                }
            }
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .combine)
    }
}

/// The total time left of a waiting setup; nothing while paused or failed.
struct SetupETAText: View {
    let reading: SetupReading

    var body: some View {
        switch reading.stage {
        case .downloading, .unpacking, .preparing:
            PreparationETAText(remaining: reading.remaining, overdue: reading.overdue)
                .lineLimit(1)
                .layoutPriority(1)
        default:
            EmptyView()
        }
    }
}

/// «Диктовка ускорится через ≈ 1 мин»: secondary, no bar (nothing waits for it).
struct BackgroundPreparationLine: View {
    let background: SetupReading.Background

    var body: some View {
        Label {
            Text(background.text)
                .contentTransition(.numericText(countsDown: true))
                .animation(.snappy, value: background.text)
                .fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: "cpu").foregroundStyle(.secondary)
        }
        .font(.callout)
        .foregroundStyle(.secondary)
        .monospacedDigit()
        .help("Первая подготовка моделей под этот Mac. Диктовка уже работает.")
    }
}

/// The same wait in the menu and on the «Попробуйте» step: the stage, a thin bar, the time left under it (the menu is
/// ≈ 300 pt: the stage keeps its whole line).
struct SetupProgressBadge: View {
    let reading: SetupReading

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Image(systemName: symbol)
                    .foregroundStyle(reading.failed ? .orange : .secondary)
                    .frame(width: 20)
                    .accessibilityHidden(true)
                Text(reading.stage.text)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .contentTransition(.numericText())
                    .animation(.snappy, value: reading.stage.text)
            }
            ProgressView(value: min(max(reading.fraction, 0), 1))
                .progressViewStyle(.linear)
                .controlSize(.small)
                .tint(reading.failed ? .orange : nil)
                .animation(.smooth, value: reading.fraction)
            Group {
                if reading.overdue {
                    Text("Дольше обычного, продолжаю…", comment: "Model preparation is past its estimate (own line in the menu)")
                } else {
                    SetupETAText(reading: reading)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .padding(.leading, 26)
        }
        .font(.callout)
        .monospacedDigit()
        .help(reading.stage.text)
        .accessibilityElement(children: .combine)
    }

    private var symbol: String {
        switch reading.stage {
        case .downloading, .unpacking, .paused: "arrow.down.circle"
        case .downloadFailed, .dictationFailed: "exclamationmark.circle"
        case .preparing, .waitingForSetup, .ready: "cpu"
        }
    }
}

/// Menu and «Попробуйте»: the setup badge while dictation is not ready yet, then the quiet background line.
struct SetupStatusLine: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            if let reading = SetupProgress.shared.reading(model: model, at: context.date) {
                if reading.isWaiting {
                    SetupProgressBadge(reading: reading)
                } else if let background = reading.background {
                    BackgroundPreparationLine(background: background)
                }
            }
        }
    }
}

// MARK: - Changing numbers

extension View {
    /// A number that changes on screen: monospaced digits, digits roll (`numericText`) when the *displayed* value
    /// changes — pass the rounded/formatted value, so high-frequency updates of the same text don't animate.
    func numericValue<V: Equatable>(_ value: V, countsDown: Bool = false) -> some View {
        monospacedDigit()
            .contentTransition(.numericText(countsDown: countsDown))
            .animation(.snappy, value: value)
    }
}

// MARK: - Previews

#if DEBUG
@MainActor
private func samplePreparation(bridged: Bool = false) -> ModelPreparation {
    let prep = ModelPreparation(listen: false)
    let now = Date()
    func load(_ id: UInt64, _ file: String, _ unit: String = "neuralEngine") -> ModelLoad {
        ModelLoad(id: id, url: URL(filePath: "/models/\(file)"), unit: unit)
    }
    prep.apply(ModelLoadEvent(load: load(1, "silero_vad_v6_fp32_explicit.mlmodelc", "cpu"), kind: .ready(source: .jit, milliseconds: 1400),
                              date: now.addingTimeInterval(-50)))
    prep.apply(ModelLoadEvent(load: load(2, "gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc"), kind: .started, date: now.addingTimeInterval(-42)))
    if bridged {
        prep.apply(ModelLoadEvent(load: load(2, "gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc"), kind: .cpuBridged, date: now.addingTimeInterval(-38)))
    }
    prep.apply(ModelLoadEvent(load: load(3, "parakeet_unified_en_ane_pal6.mlmodelc"), kind: .queued, date: now.addingTimeInterval(-40)))
    return prep
}

#Preview("Подготовка моделей") {
    Form { ModelPreparationSection(preparation: samplePreparation(bridged: true), dictationWorks: true) }
        .formStyle(.grouped)
        .frame(width: 560, height: 420)
}
#endif
