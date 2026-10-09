import AppKit
import Foundation
import SorokaMetrics
import UniformTypeIdentifiers

/// Human labels of `PerfRecorder` metrics (Settings → Диагностика and exports). The engine variant of a key
/// (`asr.decode_ms[<variant>]`) is not part of the label: the screen shows it as a secondary line.
enum MetricLabels {
    static func title(_ key: MetricKey) -> String {
        if let metric = Metric(rawValue: key.base) { return title(metric) }
        return switch key.base {
        case "dictation.hotkey_main_ms": String(localized: "Клавиша → главный поток", comment: "Latency metric")
        case "dictation.hotkey_after_idle_ms":
            String(localized: "Нажатие после простоя → обработчик", comment: "Latency metric, first key press after 5 min idle")
        case "calls.detect_ms": String(localized: "Обнаружение звонка", comment: "Latency metric: Core Audio event → call detected")
        case "dictation.segment_insert_ms": String(localized: "Вставка фрагмента при диктовке", comment: "Latency metric")
        case "insert.pasteboard_read_ms": String(localized: "Вставка через буфер обмена: ожидание", comment: "Latency metric")
        case "dictation.live_chunks": String(localized: "Фрагментов вставлено во время речи", comment: "Count metric, per dictation")
        case "dictation.live_divergences": String(localized: "Расхождения вставки во время речи", comment: "Count metric, per dictation")
        case "dictation.live_divergence_corrected": String(localized: "Расхождения исправлены на месте", comment: "Share metric")
        case "dictation.readback_corrected":
            String(localized: "Текст исправлен после диктовки", comment: "Share metric: dictations the user edited afterwards")
        case "dictation.vocab_learned":
            String(localized: "Пары добавлены в словарь по исправлениям", comment: "Event count metric")
        case "dictation.partial_ms": String(localized: "Частичная гипотеза: расчёт", comment: "Latency metric")
        case "dictation.speculation_ms": String(localized: "Упреждающее распознавание хвоста", comment: "Latency metric")
        case "dictation.speculative_hit": String(localized: "Упреждающий хвост пригодился", comment: "Share metric")
        case "dictation.turn_ms": String(localized: "Конец фразы: решение", comment: "Latency metric (Smart Turn)")
        case "dictation.turn_commit": String(localized: "Конец фразы распознан", comment: "Share metric (Smart Turn)")
        case "smart_turn.frontend_ms": String(localized: "Конец фразы: признаки звука", comment: "Latency metric (Smart Turn)")
        case "smart_turn.model_ms": String(localized: "Конец фразы: модель", comment: "Latency metric (Smart Turn)")
        case "mic.engine_start_ms": String(localized: "Запуск микрофона", comment: "Latency metric")
        case "mic.first_audio_ms": String(localized: "Нажатие → первый звук (микрофон был выключен)", comment: "Latency metric")
        case "mic.cold_lost_ms": String(localized: "Звук до первого сэмпла (не записан)", comment: "Latency metric")
        case "asr.encoder_ms": String(localized: "Энкодер", comment: "Latency metric")
        case "asr.decode_ms": String(localized: "Декодер", comment: "Latency metric")
        case "asr.decode_loop_ms": String(localized: "Цикл декодера", comment: "Latency metric")
        case "asr.rnnt_deferred": String(localized: "Отложенные шаги декодера", comment: "Count metric, per segment")
        case "lid.identify_ms": String(localized: "Определение языка", comment: "Latency metric")
        case "lid.cascade_short": String(localized: "Язык определён по короткому отрывку", comment: "Event count metric")
        case "live.encoder_ms": String(localized: "Субтитры: энкодер", comment: "Latency metric")
        case "live.decode_ms": String(localized: "Субтитры: декодер", comment: "Latency metric")
        case "live.window_ms": String(localized: "Субтитры: окно", comment: "Latency metric")
        case "live.hop_ms": String(localized: "Субтитры: шаг", comment: "Latency metric")
        case "live.chunk_to_caption_ms": String(localized: "Субтитры: звук → на экране", comment: "Latency metric")
        case "live.lid_ms": String(localized: "Субтитры: определение языка", comment: "Latency metric")
        case "live.lid_speech_s": String(localized: "Субтитры: речь до выбора языка", comment: "Duration metric, seconds")
        case "live.lid_switches": String(localized: "Субтитры: смена языка", comment: "Event count metric")
        case "model.aot": String(localized: "Загрузка заранее скомпилированной модели", comment: "Event count metric")
        case "model.aot_fallback": String(localized: "Заранее скомпилированная модель не подошла", comment: "Event count metric")
        case "model.cpu_bridge": String(localized: "Временная модель на процессоре", comment: "Event count metric")
        case "model.cpu_bridge_freed_mb":
            String(localized: "Освобождено после временной модели, МБ", comment: "Count metric, megabytes")
        case "model.ane_ready_ms": String(localized: "Подготовка для Neural Engine", comment: "Latency metric")
        case "model.ane_bridge_failed": String(localized: "Neural Engine не подготовился", comment: "Event count metric")
        case "model.cache_recovered": String(localized: "Кэш модели пересоздан", comment: "Event count metric")
        case "model.prewarm_ms": String(localized: "Фоновая подготовка модели", comment: "Latency metric")
        case "model.prewarm_failed": String(localized: "Фоновая подготовка не удалась", comment: "Event count metric")
        case "diarization.nemotron_step_ms": String(localized: "Собеседники: шаг разметки", comment: "Latency metric (diarization)")
        case "insert.accessibility": String(localized: "Вставка через Универсальный доступ", comment: "Event count metric")
        case "insert.pasteboard": String(localized: "Вставка через буфер обмена", comment: "Event count metric")
        case "insert.failed": String(localized: "Вставка не удалась", comment: "Event count metric")
        case "mic.device_change": String(localized: "Смена микрофона", comment: "Event count metric")
        case "mic.device_change_failed": String(localized: "Новый микрофон не запустился", comment: "Event count metric")
        case "dictation.audio_s": String(localized: "Длительность диктовки", comment: "Duration metric, seconds")
        case "calls.duration_s": String(localized: "Длительность звонка", comment: "Duration metric, seconds")
        case "calls.post_s_per_audio_h":
            String(localized: "Расшифровка после звонка на час звука", comment: "Duration metric: post-call pass, s per audio hour")
        case let base where base.hasPrefix("error."):
            // The area (dictation, calls…) in the title; the error code is shown under it as the variant.
            String(localized: "Ошибка: \(String(base.dropFirst("error.".count)))", comment: "Event count metric")
        default: key.base
        }
    }

    static func title(_ metric: Metric) -> String {
        switch metric {
        case .hotkeyLatency: String(localized: "Нажатие клавиши → обработчик", comment: "Latency metric")
        case .firstBufferLatency: String(localized: "Первый звук после нажатия", comment: "Latency metric")
        case .captureTail: String(localized: "Хвост записи", comment: "Latency metric")
        case .asrTail: String(localized: "Отпускание клавиши → распознано", comment: "Latency metric")
        case .postProcess: String(localized: "Обработка текста", comment: "Latency metric")
        case .insert: String(localized: "Вставка текста", comment: "Latency metric")
        case .endToEnd: String(localized: "Отпускание клавиши → текст", comment: "Latency metric")
        case .endToEndVisible: String(localized: "Отпускание клавиши → текст на экране", comment: "Latency metric")
        case .asrSegment: String(localized: "Распознавание фрагмента", comment: "Latency metric")
        case .asrRTFx: String(localized: "Скорость распознавания", comment: "Latency metric")
        case .liveChunkCompute: String(localized: "Субтитры: расчёт фрагмента", comment: "Latency metric")
        case .livePartialLatency: String(localized: "Субтитры: задержка", comment: "Latency metric")
        case .modelLoad: String(localized: "Загрузка модели", comment: "Latency metric")
        case .modelWarmup: String(localized: "Прогрев модели", comment: "Latency metric")
        }
    }
}

/// The per-launch metrics snapshot as a file: Settings → Диагностика «Экспортировать…» / «Скопировать», and in Debug
/// a copy in `~/Library/Application Support/Soroka-Dev/perf/` that survives relaunch. Metrics only.
@MainActor enum PerfSnapshotSharing {
    static let launchedAt = NSRunningApplication.current.launchDate ?? Date()

    static func snapshot(_ metrics: [String: LatencyHistogram.Summary] = PerfRecorder.shared.snapshot()) -> PerfSnapshotExport {
        PerfSnapshotExport(metrics: metrics, environment: .current(launchedAt: launchedAt), label: MetricLabels.title)
    }

    private static var stamp: String {
        launchedAt.formatted(.iso8601.year().month().day().dateSeparator(.dash).time(includingFractionalSeconds: false)
            .timeSeparator(.omitted))
    }

    /// Save panel → `<name>.json` plus the same table as `<name>.md` next to it.
    static func export() {
        let export = snapshot()
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "soroka-metrics-\(stamp).json"
        panel.allowedContentTypes = [.json]
        guard panel.runModal() == .OK, let url = panel.url, let json = try? export.json() else { return }
        let markdown = Data(export.markdown().utf8)
        Task.detached(priority: .utility) {
            try? json.write(to: url, options: .atomic)
            try? markdown.write(to: url.deletingPathExtension().appendingPathExtension("md"), options: .atomic)
        }
    }

    /// The Markdown table on the pasteboard (also as JSON for tools that read it).
    static func copy() {
        let export = snapshot()
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(export.markdown(), forType: .string)
        if let json = try? export.json() { pasteboard.setData(json, forType: NSPasteboard.PasteboardType(UTType.json.identifier)) }
    }

    #if DEBUG
    static let persistDirectory = DevTools.root.appending(path: "perf", directoryHint: .isDirectory)

    /// Writes this launch's snapshot to `Soroka-Dev/perf/<launch time>.json` (after each dictation, periodically and
    /// on quit), so the numbers survive a relaunch.
    static func persist() {
        let metrics = PerfRecorder.shared.snapshot()
        guard !metrics.isEmpty, let json = try? snapshot(metrics).json() else { return }
        let directory = persistDirectory, url = persistDirectory.appending(path: "\(stamp).json")
        Task.detached(priority: .utility) {
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try? json.write(to: url, options: .atomic)
        }
    }

    /// Synchronous variant for `applicationWillTerminate` (a detached write may not run before exit).
    static func persistNow() {
        let metrics = PerfRecorder.shared.snapshot()
        guard !metrics.isEmpty, let json = try? snapshot(metrics).json() else { return }
        try? FileManager.default.createDirectory(at: persistDirectory, withIntermediateDirectories: true)
        try? json.write(to: persistDirectory.appending(path: "\(stamp).json"), options: .atomic)
    }

    /// Every 5 minutes while the app runs (calls and captions record metrics without a dictation).
    static func startPeriodicPersist() {
        Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(300))
                persist()
            }
        }
    }
    #endif
}
