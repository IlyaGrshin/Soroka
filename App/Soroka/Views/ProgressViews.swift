#if DEBUG
import SorokaInference // previews only
#endif
import SwiftUI

// MARK: - Model preparation

/// «Готовлю модели для этого Mac»: per-model rows and the overall bar (onboarding, Settings → Модели).
/// Shows nothing when no model took noticeable time to prepare.
struct ModelPreparationSection: View {
    var preparation = ModelPreparation.shared
    /// Dictation already runs (CPU bridge) while the Neural Engine models are being prepared.
    var dictationWorks = false
    var title: LocalizedStringKey = "Готовлю модели для этого Mac"

    var body: some View {
        let rows = preparation.rows
        if !rows.isEmpty {
            Section {
                if let summary = preparation.summary {
                    ModelPreparationOverall(summary: summary, dictationWorks: dictationWorks)
                } else {
                    SetupStatusLabel(state: .done, localized: rows.contains { if case .failed = $0.state { true } else { false } }
                                     ? "Подготовка завершена с ошибками" : "Модели готовы")
                }
                ForEach(rows) { row in
                    ModelPreparationRowView(row: row, now: preparation.now)
                }
            } header: {
                Text(title)
            } footer: {
                Text("Это происходит один раз после установки моделей или обновления macOS: Core ML и Neural Engine собирают модели под этот Mac. Время указано примерно. Потом модели загружаются за доли секунды.")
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
                Text("Готово \(summary.readyCount) из \(summary.total)")
                    .contentTransition(.numericText())
                Spacer()
                PreparationETAText(remaining: summary.remaining, overdue: summary.overdue)
            }
            .font(.callout)
            .foregroundStyle(.secondary)
            .monospacedDigit()
            .animation(.snappy, value: summary.readyCount)
            if dictationWorks {
                SetupStatusLabel(state: .done, localized: "Диктовка уже работает: пока на CPU, потом быстрее")
                    .font(.callout)
            }
        }
        .padding(.vertical, 2)
    }
}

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
        case .waiting: String(localized: "В очереди", comment: "Model preparation state")
        case .preparing: row.unit == "neuralEngine" ? String(localized: "Собираю для Neural Engine…") : String(localized: "Собираю для этого Mac…")
        case .bridged: String(localized: "Уже работает на CPU, Neural Engine готовится")
        case .ready: String(localized: "Готово", comment: "Model preparation state")
        case .failed(let message): String(localized: "Не удалось: \(message)", comment: "Model preparation failed with an error message")
        }
    }

    private var detail: String {
        switch row.state {
        case .waiting:
            return ApproxDuration.text(row.estimate)
        case .preparing, .bridged:
            let elapsed = ApproxDuration.elapsed(row.elapsed(at: now) ?? 0)
            if row.isOverdue(at: now) { return String(localized: "\(elapsed) · дольше обычного, продолжаю…") }
            return String(localized: "\(elapsed) · осталось \(ApproxDuration.text(row.remaining(at: now) ?? 0))", comment: "Elapsed · time left")
        case .ready(let seconds):
            return String(localized: "за \(ApproxDuration.spent(seconds))", comment: "Model prepared in this time, e.g. «in 1 min 12 s»")
        case .failed:
            return ""
        }
    }
}

// MARK: - Setup (first run)

/// The first-run wait in a form (onboarding «Языки»): one bar from the download to «Диктовка готова», one line of
/// stage text with the total time left, then a quiet line for the models still preparing in the background.
struct SetupProgressSection: View {
    @Environment(AppModel.self) private var model
    var delivery = ModelDelivery.shared
    var preparation = ModelPreparation.shared

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            if let reading = SetupProgress.shared.reading(model: model, delivery: delivery, preparation: preparation,
                                                          at: context.date) {
                Section {
                    SetupProgressContent(reading: reading)
                } footer: {
                    if reading.stage == .preparing {
                        Text("Это происходит один раз после установки моделей или обновления macOS. Потом диктовка запускается за доли секунды.")
                    }
                }
            }
        }
    }
}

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

/// «Модели для звонков и субтитров готовятся в фоне, осталось ≈ 3 мин»: secondary, no bar (nothing waits for it).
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
        .help("Первая подготовка моделей под этот Mac. Диктовка уже работает. Если начать звонок раньше, субтитры могут появиться не сразу.")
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

// MARK: - Post-call processing

/// «Обрабатываю звонок…»: stage, bar and time left (menu: compact; calls window: full).
struct PostCallProgressView: View {
    let status: PostCallStatus
    var compact = false

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            if compact {
                compactBody(at: context.date)
            } else {
                fullBody(at: context.date)
            }
        }
    }

    /// Menu (≈ 300 pt): title and elapsed time; the bar; the stage and the time left. Every line stays one line.
    private func compactBody(at date: Date) -> some View {
        let remaining = status.remaining(at: date)
        let elapsed = ApproxDuration.elapsed(max(date.timeIntervalSince(status.startedAt), 0))
        return VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                ProgressView().controlSize(.small).frame(width: 20)
                Text("Обрабатываю звонок…").lineLimit(1)
                Spacer(minLength: 4)
                Text(elapsed)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .fixedSize()
            }
            bar
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(status.stage.title)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .help(status.stage.title)
                    .contentTransition(.numericText())
                    .animation(.snappy, value: status.stage.title)
                Spacer(minLength: 4)
                if let remaining {
                    let text = String(localized: "осталось \(ApproxDuration.text(remaining))", comment: "Time left, e.g. «≈ 40 s left»")
                    Text(text)
                        .lineLimit(1)
                        .layoutPriority(1)
                        .contentTransition(.numericText(countsDown: true))
                        .animation(.snappy, value: text)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .monospacedDigit()
        }
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var bar: some View {
        if let fraction = status.fraction {
            ProgressView(value: min(max(fraction, 0), 1))
                .progressViewStyle(.linear)
                .controlSize(compact ? .small : .regular)
                .animation(.smooth, value: fraction)
        } else {
            ProgressView().progressViewStyle(.linear).controlSize(compact ? .small : .regular)
        }
    }

    private func fullBody(at date: Date) -> some View {
        let remaining = status.remaining(at: date)
        let elapsed = ApproxDuration.elapsed(max(date.timeIntervalSince(status.startedAt), 0))
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Обрабатываю звонок…")
                    Text(status.stage.title)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                        .contentTransition(.numericText())
                        .animation(.snappy, value: status.stage.title)
                }
                Spacer(minLength: 4)
                VStack(alignment: .trailing, spacing: 1) {
                    if let remaining {
                        let text = String(localized: "осталось \(ApproxDuration.text(remaining))", comment: "Time left, e.g. «≈ 40 s left»")
                        Text(text)
                            .contentTransition(.numericText(countsDown: true))
                            .animation(.snappy, value: text)
                    }
                    Text(elapsed)
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                        .contentTransition(.numericText())
                }
                .monospacedDigit()
                .foregroundStyle(.secondary)
            }
            bar
            Text("\(ApproxDuration.spent(status.audioSeconds)) звука · обычно \(ApproxDuration.text(status.expectedTotal)) на этом Mac")
                .font(.caption)
                .foregroundStyle(.tertiary)
                .monospacedDigit()
        }
        .accessibilityElement(children: .combine)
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

// MARK: - Elapsed

/// «0:12» since `since`, ticking once a second (waits without an estimate).
struct ElapsedText: View {
    let since: Date

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let text = ApproxDuration.elapsed(context.date.timeIntervalSince(since))
            Text(text)
                .monospacedDigit()
                .contentTransition(.numericText())
                .animation(.snappy, value: text)
        }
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
    prep.apply(ModelLoadEvent(load: load(3, "nemotron_diar_very_low_pal6.mlmodelc"), kind: .queued, date: now.addingTimeInterval(-40)))
    prep.apply(ModelLoadEvent(load: load(4, "parakeet_unified_en_ane_pal6.mlmodelc"), kind: .queued, date: now.addingTimeInterval(-40)))
    return prep
}

#Preview("Подготовка моделей") {
    Form { ModelPreparationSection(preparation: samplePreparation(bridged: true), dictationWorks: true) }
        .formStyle(.grouped)
        .frame(width: 560, height: 420)
}

#Preview("Обработка звонка") {
    let status = PostCallStatus(stage: .recognizing(.ru, done: 14, total: 52), audioSeconds: 2400,
                                startedAt: .now.addingTimeInterval(-9), fraction: 0.4, passFraction: 0.3,
                                passStartedAt: .now.addingTimeInterval(-6), expectedTotal: 29)
    VStack(spacing: 20) {
        PostCallProgressView(status: status, compact: true).frame(width: 300)
        Divider()
        PostCallProgressView(status: status).frame(width: 460)
    }
    .padding()
}
#endif
