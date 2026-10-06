#if DEBUG
import AppKit
import Charts
import SorokaMetrics
import SorokaPipelines
import SwiftUI

/// «Инструменты разработчика» window: dictation waterfall, resources, captured data.
struct DevToolsView: View {
    @State private var tools = DevTools.shared

    var body: some View {
        Group {
            if tools.enabled {
                TabView {
                    Tab("Водопад" as String, systemImage: "chart.bar.doc.horizontal") { WaterfallTab() }
                    Tab("Субтитры и звонки" as String, systemImage: "captions.bubble") { CaptionsTab() }
                    Tab("Ресурсы" as String, systemImage: "cpu") { ResourcesTab() }
                    Tab("Данные" as String, systemImage: "tray.full") { DataTab() }
                }
            } else {
                ContentUnavailableView {
                    Label("Инструменты выключены" as String, systemImage: "hammer")
                } description: {
                    Text(verbatim: "Включите их в Настройках → Диагностика.")
                } actions: {
                    Button("Включить" as String) { tools.enabled = true }
                }
            }
        }
        .environment(tools)
    }
}

// MARK: - Водопад

private struct WaterfallTab: View {
    @Environment(DevTools.self) private var tools
    @State private var selection: String?
    @State private var overviewCount = 20

    private var sessions: [DevSessionRecord] { tools.sessions.filter { $0.kind == "dictation" } }
    private var selected: DevSessionRecord? { sessions.first { $0.id == selection } ?? sessions.first }

    var body: some View {
        if sessions.isEmpty {
            ContentUnavailableView("Диктовок пока нет" as String, systemImage: "waveform",
                                   description: Text(verbatim: "Удерживайте Fn и продиктуйте фразу. Здесь появится каждая стадия по времени."))
        } else {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    GroupBox {
                        OverviewChart(sessions: Array(sessions.prefix(overviewCount)), selection: $selection)
                    } label: {
                        HStack {
                            Text(verbatim: "Последние диктовки (мс от нажатия Fn; щёлкните строку)")
                            Spacer()
                            Picker("", selection: $overviewCount) {
                                Text(verbatim: "10").tag(10); Text(verbatim: "20").tag(20); Text(verbatim: "50").tag(50)
                            }
                            .pickerStyle(.segmented).fixedSize()
                        }
                    }
                    if let selected {
                        GroupBox("Диктовка \(selected.date.formatted(date: .omitted, time: .standard))" as String) {
                            SessionDetail(record: selected)
                        }
                    }
                    GroupBox("По всем диктовкам (\(sessions.count)): P50 / P95, мс" as String) {
                        SummaryTable(rows: DevStats.summary(sessions))
                    }
                    HStack {
                        Button("Очистить список" as String) { tools.clearSessions() }
                        Text(verbatim: "Журнал на диске не трогается.").foregroundStyle(.secondary)
                    }
                }
                .padding()
            }
        }
    }
}

/// Session label on the Y axis.
private func label(_ r: DevSessionRecord) -> String {
    r.date.formatted(date: .omitted, time: .standard)
}

private struct OverviewChart: View {
    let sessions: [DevSessionRecord]
    @Binding var selection: String?
    @State private var picked: String?

    private static let lanes: Set<String> = [DictationWaterfall.Lane.fn, DictationWaterfall.Lane.mic, DictationWaterfall.Lane.insert]

    var body: some View {
        Chart {
            ForEach(sessions) { session in
                ForEach(Array(session.spans.enumerated()), id: \.offset) { _, span in
                    if Self.lanes.contains(span.lane) {
                        BarMark(xStart: .value("Начало" as String, span.start), xEnd: .value("Конец" as String, span.end),
                                y: .value("Диктовка" as String, label(session)), height: .ratio(span.lane == DictationWaterfall.Lane.fn ? 0.8 : 0.45))
                            .foregroundStyle(by: .value("Стадия" as String, StageKind.of(span)))
                            .opacity(session.id == (selection ?? sessions.first?.id) ? 1 : 0.55)
                    }
                }
                ForEach(Array(session.points.enumerated()), id: \.offset) { _, point in
                    if point.lane == DictationWaterfall.Lane.partials {
                        PointMark(x: .value("t" as String, point.t), y: .value("Диктовка" as String, label(session)))
                            .symbolSize(10)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .chartForegroundStyleScale(StageKind.scale)
        .chartXAxisLabel("мс от Fn↓" as String)
        .chartYSelection(value: $picked)
        .frame(height: max(140, CGFloat(sessions.count) * 22 + 40))
        .onChange(of: picked) {
            if let picked, let match = sessions.first(where: { label($0) == picked }) { selection = match.id }
        }
    }
}

/// Colour groups for spans (labels carry segment numbers).
enum StageKind {
    static func of(_ span: DevSpan) -> String {
        let l = span.label
        if l.hasPrefix("Fn удерживается") { return "Fn удерживается" }
        if l.hasPrefix("Fn↑") { return "Fn↑ → вставлено" }
        if l.hasPrefix("запуск") { return "старт микрофона" }
        if l.hasPrefix("речь до первого") { return "потеря начала" }
        if l.hasPrefix("речь") { return "речь" }
        if l.hasPrefix("конец речи") { return "пауза → нарезка" }
        if l.hasPrefix("нарезка") { return "нарезка → текст" }
        if l.contains("энкодер") { return "энкодер" }
        if l.contains("декодер") { return "декодер" }
        if l.hasPrefix("частичная") { return "частичная" }
        if l.hasPrefix("спекуляция") { return "спекуляция" }
        if l.hasPrefix("вставка") { return "вставка" }
        return "ASR"
    }

    static let scale: KeyValuePairs<String, Color> = [
        "Fn удерживается": .gray.opacity(0.35), "Fn↑ → вставлено": .orange, "старт микрофона": .teal,
        "потеря начала": .red, "речь": .green, "пауза → нарезка": .yellow, "нарезка → текст": .mint,
        "энкодер": .blue, "декодер": .indigo, "частичная": .purple, "спекуляция": .cyan, "вставка": .pink, "ASR": .brown,
    ]
}

private struct SessionDetail: View {
    let record: DevSessionRecord

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Chart {
                ForEach(Array(record.spans.enumerated()), id: \.offset) { _, span in
                    BarMark(xStart: .value("Начало" as String, span.start), xEnd: .value("Конец" as String, max(span.end, span.start + 1)),
                            y: .value("Дорожка" as String, span.lane), height: .ratio(0.6))
                        .foregroundStyle(by: .value("Стадия" as String, StageKind.of(span)))
                        .annotation(position: .overlay, alignment: .leading) {
                            if span.end - span.start > 120 {
                                Text(span.label).font(.caption2).foregroundStyle(.primary).lineLimit(1)
                            }
                        }
                }
                ForEach(Array(record.points.enumerated()), id: \.offset) { _, point in
                    PointMark(x: .value("t" as String, point.t), y: .value("Дорожка" as String, point.lane))
                        .symbolSize(point.lane == DictationWaterfall.Lane.partials ? 20 + point.value * 6 : 40)
                        .foregroundStyle(point.lane == DictationWaterfall.Lane.partials ? Color.purple : Color.primary)
                }
            }
            .chartForegroundStyleScale(StageKind.scale)
            .chartYScale(domain: DictationWaterfall.Lane.all)
            .chartXAxisLabel("мс от Fn↓" as String)
            .frame(height: 260)
            Text(verbatim: "Энкодер/декодер внутри прохода ASR показаны по замерам движка (выровнены к концу прохода). Точки «Частичные» показывают обновления оверлея, их размер равен числу стабильных слов.")
                .font(.caption).foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
                ForEach(record.metrics.keys.sorted(), id: \.self) { key in
                    GridRow {
                        Text(DevMetricTitle.title(key)).foregroundStyle(.secondary)
                        Text(record.metrics[key]!, format: .number.precision(.fractionLength(0...1))).monospacedDigit().contentTransition(.numericText())
                    }
                }
                ForEach(record.samples.keys.sorted(), id: \.self) { key in
                    let values = record.samples[key]!
                    GridRow {
                        Text(DevMetricTitle.title(key)).foregroundStyle(.secondary)
                        Text(verbatim: "n=\(values.count)  P50 \(fmt(DevStats.percentile(values, 50)))  P95 \(fmt(DevStats.percentile(values, 95)))  max \(fmt(values.max()))")
                            .monospacedDigit()
                    }
                }
                ForEach(record.labels.keys.sorted(), id: \.self) { key in
                    GridRow {
                        Text(key).foregroundStyle(.secondary)
                        Text(record.labels[key]!).textSelection(.enabled)
                    }
                }
            }
            .font(.callout)
        }
    }
}

private func fmt(_ v: Double?) -> String {
    v.map { $0.formatted(.number.precision(.fractionLength(0...1))) } ?? "—"
}

private struct SummaryTable: View {
    let rows: [DevStats.Row]

    var body: some View {
        Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 4) {
            GridRow {
                Text(verbatim: "Стадия").gridColumnAlignment(.leading)
                Text(verbatim: "n"); Text(verbatim: "P50"); Text(verbatim: "P95"); Text(verbatim: "max")
            }
            .font(.callout.weight(.semibold))
            Divider()
            ForEach(rows) { row in
                GridRow {
                    VStack(alignment: .leading, spacing: 0) {
                        Text(DevMetricTitle.title(row.key))
                        Text(row.key).font(.caption2).foregroundStyle(.tertiary)
                    }
                    Text(verbatim: "\(row.count)")
                    Text(fmt(row.p50)); Text(fmt(row.p95)); Text(fmt(row.max))
                }
                .monospacedDigit()
            }
        }
        .font(.callout)
    }
}

enum DevMetricTitle {
    static let titles: [String: String] = [
        "word_visible_ms": "слово сказано → видно в оверлее",
        "word_inserted_ms": "слово сказано → вставлено",
        "speech_end_to_cut_ms": "конец речи → нарезка сегмента",
        "cut_to_text_ms": "нарезка → текст сегмента",
        "text_to_insert_start_ms": "текст готов → начало вставки",
        "insert_ms": "вставка сегмента",
        "cut_to_inserted_ms": "нарезка → вставлено",
        "speech_end_to_inserted_ms": "конец речи → вставлено",
        "asr_encoder_ms": "энкодер (сегменты)",
        "asr_decoder_ms": "декодер (сегменты)",
        "asr_segment_pass_ms": "проход ASR: сегмент",
        "asr_speculation_pass_ms": "проход ASR: спекуляция",
        "asr_partial_pass_ms": "проход ASR: частичная",
        "partial_interval_ms": "интервал между частичными",
        "turn_ms": "Smart Turn",
        "mic_engine_start_ms": "запуск AVAudioEngine",
        "fn_down_to_mic_started_ms": "Fn↓ → микрофон запущен",
        "fn_down_to_first_sample_ms": "Fn↓ → первый сэмпл (потеря)",
        "fn_down_to_first_chunk_ms": "Fn↓ → первый звук в конвейере",
        "fn_down_to_first_partial_ms": "Fn↓ → первая частичная",
        "fn_up_to_capture_stop_ms": "Fn↑ → запись остановлена",
        "fn_up_to_text_ms": "Fn↑ → текст готов",
        "fn_up_to_last_insert_ms": "Fn↑ → последняя вставка",
        "audio_s": "звук, с",
        "segments": "сегментов",
        "turn_commits": "нарезок по Smart Turn",
        "partials": "частичных показано",
        "partial_updates": "обновлений частичных",
        "partial_rewrites": "переписанных слов",
        "asr_passes": "проходов ASR",
        "asr_compute_ms_total": "счёт ASR всего",
        "speculative_hit": "хвост из спекуляции",
        "cpu_avg_pct": "CPU среднее, %",
        "cpu_max_pct": "CPU максимум, %",
        "footprint_mb": "память (footprint), МБ",
        "dropped_events": "потеряно событий",
        "duration_s": "длительность, с",
        "captions": "строк субтитров",
        "speakers": "собеседников в субтитрах",
        "live.hop_ms": "счёт прохода субтитров",
        "live.word_first_seen_ms": "слово сказано → впервые видно",
        "live.word_committed_ms": "слово сказано → зафиксировано",
        "live.en_commit_lag_ms": "EN: звук пришёл → текст (очередь + счёт)",
        "live.compute_ms_per_audio_s": "счёт субтитров на 1\u{00A0}с звука",
        "live.audio_s": "звук субтитров, с",
        "live.speaker_label_ms": "конец реплики → метка собеседника",
        "live.speaker_step_ms": "шаг Nemotron (живые метки)",
        "live.lid_ms": "язык: решение (счёт)",
        "live.lid_speech_s": "язык: речи до решения, с",
        "live.lid_decided_at_s": "язык: решён на секунде",
        "live.lid_confidence": "язык: уверенность",
        "live.lid_switch_at_s": "язык: переключение на секунде",
        "live.lid_speaker_ms": "язык: проверка собеседника (счёт)",
        "post.diarize_ms": "после звонка: диаризация (с загрузкой)",
        "post.lid_ms": "после звонка: язык реплик",
        "post.asr_ms[ru]": "после звонка: распознавание RU",
        "post.asr_ms[en]": "после звонка: распознавание EN",
        "post.turns[ru]": "после звонка: реплик RU",
        "post.turns[en]": "после звонка: реплик EN",
        "post.audio_s": "после звонка: звук, с",
        "post.total_ms": "после звонка: всего",
    ]

    static func title(_ key: String) -> String {
        if let t = titles[key] { return t }
        if key.hasPrefix("cpu_pct[") { return "CPU % · " + key.dropFirst(8).dropLast() }
        return key
    }
}

// MARK: - Субтитры и звонки

/// Captions-only sessions and call recordings (`DevCapture.captionsSession`): one row per session, its metrics,
/// and P50/P95 across sessions.
private struct CaptionsTab: View {
    @Environment(DevTools.self) private var tools
    @State private var selection: String?

    private var sessions: [DevSessionRecord] { tools.sessions.filter { $0.kind == "captions" || $0.kind == "call" } }
    private var selected: DevSessionRecord? { sessions.first { $0.id == selection } ?? sessions.first }

    var body: some View {
        if sessions.isEmpty {
            ContentUnavailableView("Сессий субтитров пока нет" as String, systemImage: "captions.bubble",
                                   description: Text(verbatim: "Включите субтитры или запишите звонок. Здесь появятся задержки слов, счёт, метки собеседников, язык и стадии после звонка."))
        } else {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    GroupBox("Сессии (щёлкните строку)" as String) {
                        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                            GridRow {
                                Text(verbatim: "Время"); Text(verbatim: "Вид"); Text(verbatim: "Язык"); Text(verbatim: "Длит., с"); Text(verbatim: "Слово → видно P50/P95")
                                Text(verbatim: "→ зафикс. P95"); Text(verbatim: "Счёт, мс/с"); Text(verbatim: "Метка P95"); Text(verbatim: "После звонка, мс")
                            }
                            .font(.callout.weight(.semibold))
                            Divider()
                            ForEach(sessions) { session in
                                CaptionsSessionRow(record: session, selected: session.id == selected?.id)
                                    .contentShape(.rect)
                                    .onTapGesture { selection = session.id }
                            }
                        }
                        .font(.callout)
                    }
                    if let selected {
                        GroupBox("\(selected.kind == "call" ? "Звонок" : "Субтитры") \(selected.date.formatted(date: .omitted, time: .standard))" as String) {
                            MetricsGrid(record: selected)
                        }
                    }
                    GroupBox("По всем сессиям (\(sessions.count)): P50 / P95" as String) {
                        SummaryTable(rows: DevStats.summary(sessions))
                    }
                }
                .padding()
            }
        }
    }
}

private struct CaptionsSessionRow: View {
    let record: DevSessionRecord
    let selected: Bool

    private func p(_ key: String, _ q: Double) -> String { fmt(DevStats.percentile(record.values(key), q)) }

    var body: some View {
        GridRow {
            Text(record.date.formatted(date: .omitted, time: .standard))
            Text(verbatim: record.kind == "call" ? "звонок" : "субтитры")
            Text(record.labels["lid_language"].map { "\(record.labels["lang"] ?? "") → \($0)" } ?? record.labels["lang"] ?? "—")
            Text(fmt(record.metrics["duration_s"]))
            Text(verbatim: "\(p("live.word_first_seen_ms", 50)) / \(p("live.word_first_seen_ms", 95))")
            Text(p("live.word_committed_ms", 95))
            Text(p("live.compute_ms_per_audio_s", 50))
            Text(p("live.speaker_label_ms", 95))
            Text(p("post.total_ms", 50))
        }
        .monospacedDigit()
        .fontWeight(selected ? .semibold : .regular)
    }
}

/// Per-session scalars, per-event distributions and labels.
private struct MetricsGrid: View {
    let record: DevSessionRecord

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
            ForEach(record.metrics.keys.sorted(), id: \.self) { key in
                GridRow {
                    Text(DevMetricTitle.title(key)).foregroundStyle(.secondary)
                    Text(record.metrics[key]!, format: .number.precision(.fractionLength(0...1))).monospacedDigit().contentTransition(.numericText())
                }
            }
            ForEach(record.samples.keys.sorted(), id: \.self) { key in
                let values = record.samples[key]!
                GridRow {
                    Text(DevMetricTitle.title(key)).foregroundStyle(.secondary)
                    Text(values.count == 1 ? fmt(values[0])
                         : "n=\(values.count)  P50 \(fmt(DevStats.percentile(values, 50)))  P95 \(fmt(DevStats.percentile(values, 95)))  max \(fmt(values.max()))")
                        .monospacedDigit()
                }
            }
            ForEach(record.labels.keys.sorted(), id: \.self) { key in
                GridRow {
                    Text(key).foregroundStyle(.secondary)
                    Text(record.labels[key]!).textSelection(.enabled)
                }
            }
        }
        .font(.callout)
    }
}

// MARK: - Ресурсы

private struct ResourcesTab: View {
    @Environment(DevTools.self) private var tools
    @State private var perf: [(key: String, summary: LatencyHistogram.Summary)] = []
    @State private var loads: [DevModelLoad] = []

    private var monitor: DevResourceMonitor { tools.resources }

    /// Top thread groups over the visible window.
    private var topGroups: [String] {
        var sum: [String: Double] = [:]
        for l in monitor.loads { for (g, v) in l.cpuPercentByGroup { sum[g, default: 0] += v } }
        return sum.sorted { $0.value > $1.value }.prefix(6).map(\.key)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if let latest = monitor.latest {
                    HStack(spacing: 24) {
                        stat("CPU", "\(Int(latest.cpuPercent.rounded())) %")
                        stat("Память", ByteCountFormatter.string(fromByteCount: Int64(latest.footprintBytes), countStyle: .memory))
                        stat("Резидентная", ByteCountFormatter.string(fromByteCount: Int64(latest.residentBytes), countStyle: .memory))
                        stat("Потоков", "\(latest.threadCount)")
                        stat("Нагрев", latest.thermalState.name)
                        stat("Питание", latest.powerSource + (latest.lowPowerMode ? ", экономия" : ""))
                    }
                }
                GroupBox("CPU процесса по группам потоков, % одного ядра (\(Int(DevResourceMonitor.hz))\u{00A0}Гц, 2\u{00A0}мин)" as String) {
                    let groups = topGroups
                    Chart {
                        ForEach(monitor.loads) { load in
                            ForEach(groups, id: \.self) { group in
                                AreaMark(x: .value("Время" as String, load.time), y: .value("CPU" as String, load.cpuPercentByGroup[group] ?? 0))
                                    .foregroundStyle(by: .value("Группа" as String, group))
                            }
                            LineMark(x: .value("Время" as String, load.time), y: .value("Всего" as String, load.cpuPercent), series: .value("s" as String, "всего"))
                                .foregroundStyle(.primary)
                                .lineStyle(StrokeStyle(lineWidth: 1))
                        }
                    }
                    .frame(height: 220)
                }
                GroupBox("Группы потоков сейчас" as String) {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 3) {
                        ForEach((monitor.latest?.cpuPercentByGroup ?? [:]).sorted { $0.value > $1.value }, id: \.key) { group, cpu in
                            GridRow {
                                Text(group)
                                Text(verbatim: "\(cpu.formatted(.number.precision(.fractionLength(1)))) %").numericValue(Int(cpu * 10))
                            }
                        }
                    }
                    .font(.callout)
                    Text(verbatim: "Потоки без имени: пул Swift Concurrency и GCD, там идут конвейер диктовки, ASR и вставка. Вклад моделей показан в таблице ниже.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                GroupBox("Счёт моделей за запуск (PerfRecorder), мс" as String) {
                    Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 3) {
                        GridRow {
                            Text(verbatim: "Ключ").gridColumnAlignment(.leading)
                            Text(verbatim: "n"); Text(verbatim: "P50"); Text(verbatim: "P95"); Text(verbatim: "max")
                        }
                        .font(.callout.weight(.semibold))
                        ForEach(perf, id: \.key) { key, s in
                            GridRow {
                                Text(key).lineLimit(1).truncationMode(.middle)
                                Text(verbatim: "\(s.count)"); Text(fmt(s.p50)); Text(fmt(s.p95)); Text(fmt(s.max))
                            }
                            .numericValue(s.count)
                        }
                    }
                    .font(.callout)
                }
                GroupBox("Загрузка моделей (CoreAIRunner)" as String) {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 3) {
                        ForEach(loads) { load in
                            GridRow {
                                Text(load.date.formatted(date: .omitted, time: .standard)).foregroundStyle(.secondary)
                                Text(load.model).lineLimit(1).truncationMode(.middle)
                                Text(load.computeUnit)
                                Text(load.source).bold()
                                Text(verbatim: "\(fmt(load.milliseconds))\u{00A0}мс").monospacedDigit().contentTransition(.numericText())
                            }
                        }
                    }
                    .font(.callout)
                    Text(verbatim: "aot: .aimodelc импортирован сейчас; aotCache: уже в кэше; cache: JIT из кэша; jit: специализация на устройстве; +cpuBridge: пока ANE компилируется, работает CPU; aneReady: переход на ANE.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding()
        }
        .task {
            while !Task.isCancelled {
                perf = PerfRecorder.shared.snapshot()
                    .filter { $0.key.contains("_ms") && !$0.key.hasPrefix("dictation.") || $0.key.contains("[") }
                    .sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
                loads = DevProbe.modelLoads.reversed()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private func stat(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3).numericValue(value)
        }
    }
}

// MARK: - Данные

private struct DataTab: View {
    @Environment(DevTools.self) private var tools
    @State private var store = DevDatasetStore(directory: DevTools.shared.capture.dictationDirectory)

    var body: some View {
        @Bindable var tools = tools
        VStack(alignment: .leading, spacing: 12) {
            Form {
                Toggle("Сохранять звук и текст для бенча" as String, isOn: $tools.captureEnabled)
                LabeledContent("Журнал (только метрики)" as String) {
                    HStack {
                        Button("Экспорт…" as String) { tools.journal.export() }
                        Button("Показать в Finder" as String) { Finder.reveal(tools.journal.directory) }
                    }
                }
                LabeledContent("Набор данных" as String) {
                    HStack {
                        let c = store.counts
                        Text(verbatim: "\(c.total) записей, с эталоном \(c.labeled), исправлено \(c.corrected), плохих \(c.bad)")
                            .numericValue([c.total, c.labeled, c.corrected, c.bad]).foregroundStyle(.secondary)
                        Button("Показать в Finder" as String) { Finder.reveal(DevTools.root.appending(path: "dataset")) }
                        Button("Обновить" as String) { Task { await tools.capture.sync(); store.reload() } }
                    }
                }
            }
            .formStyle(.grouped)
            .frame(height: 170)
            Text(verbatim: "Бенч: soroka-bench asr --manifest dev … (берёт записи с эталоном, кроме помеченных «плохо»).")
                .font(.caption).foregroundStyle(.secondary).padding(.horizontal)
            List(store.entries) { entry in
                ReviewRow(entry: entry, playing: store.playing == entry.id,
                          play: { store.togglePlay(entry) }, save: { store.update($0) })
            }
        }
        .task { await tools.capture.sync(); store.reload() }
    }
}

private struct ReviewRow: View {
    let entry: DevDatasetStore.Entry
    let playing: Bool
    let play: () -> Void
    let save: (DevDatasetItem) -> Void
    @State private var reference = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Button(action: play) { Image(systemName: playing ? "stop.fill" : "play.fill") }
                    .buttonStyle(.borderless)
                Text(entry.item.date.formatted(date: .abbreviated, time: .standard)).foregroundStyle(.secondary)
                Text(verbatim: "\(entry.item.durationS.formatted(.number.precision(.fractionLength(1))))\u{00A0}с").monospacedDigit().foregroundStyle(.secondary)
                Text(entry.item.label).font(.caption).padding(.horizontal, 6).background(.quaternary, in: .capsule)
                Spacer()
                Button { mark("good") } label: { Image(systemName: entry.item.review == "good" ? "hand.thumbsup.fill" : "hand.thumbsup") }
                    .buttonStyle(.borderless).help("Хорошая запись" as String)
                Button { mark("bad") } label: { Image(systemName: entry.item.review == "bad" ? "hand.thumbsdown.fill" : "hand.thumbsdown") }
                    .buttonStyle(.borderless).help("Плохая запись, не брать в бенч" as String)
            }
            Text(entry.item.hypText).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
            HStack {
                TextField("Эталон (что было сказано)" as String, text: $reference, axis: .vertical)
                    .textFieldStyle(.roundedBorder)
                Button("Сохранить" as String) {
                    var item = entry.item
                    item.refText = reference.isEmpty ? nil : reference
                    item.corrected = reference != entry.item.insertedText
                    item.label = "manual"
                    save(item)
                }
                .disabled(reference == (entry.item.refText ?? ""))
            }
        }
        .padding(.vertical, 4)
        .onAppear { reference = entry.item.refText ?? "" }
    }

    private func mark(_ value: String) {
        var item = entry.item
        item.review = item.review == value ? nil : value
        save(item)
    }
}

// MARK: - Настройки → Диагностика

/// Section in Settings → Диагностика (Debug builds only).
struct DevToolsSettingsSection: View {
    @State private var tools = DevTools.shared
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        @Bindable var tools = tools
        Section {
            Toggle("Инструменты разработчика" as String, isOn: $tools.enabled)
            Toggle("Сохранять звук и текст для бенча" as String, isOn: $tools.captureEnabled)
                .disabled(!tools.enabled)
            HStack {
                Button("Открыть окно" as String) {
                    openWindow(id: "devtools")
                    NSApp.activate()
                }
                Button("Экспорт журнала…" as String) { tools.journal.export() }
                Button("Папка" as String, systemImage: "folder") { Finder.reveal(DevTools.root) }
            }
            .disabled(!tools.enabled)
        } header: {
            Text(verbatim: "Инструменты разработчика (только Debug)")
        } footer: {
            Text(verbatim: "Водопад каждой диктовки, ресурсы процесса и журнал метрик (без текста и звука) в ~/Library/Application Support/Soroka-Dev. Сохранение звука и текста включается отдельно: WAV, распознанный и вставленный текст и ваши правки через 10\u{00A0}с после вставки (эталон для бенча).")
        }
    }
}
#endif
