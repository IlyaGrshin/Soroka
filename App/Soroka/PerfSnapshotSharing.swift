import AppKit
import Foundation
import SorokaMetrics
import UniformTypeIdentifiers

/// Human labels of `PerfRecorder` metrics (developer settings → Диагностика, exports and the support report; not
/// localized). The engine variant of a key (`asr.decode_ms[<variant>]`) is not part of the label: the screen shows it
/// as a secondary line.
enum MetricLabels {
    static func title(_ key: MetricKey) -> String {
        if let metric = Metric(rawValue: key.base) { return title(metric) }
        return switch key.base {
        case "dictation.hotkey_main_ms": "Клавиша → главный поток"
        case "dictation.hotkey_after_idle_ms":
            "Нажатие после простоя → обработчик"
        case "calls.detect_ms": "Обнаружение звонка"
        case "dictation.segment_insert_ms": "Вставка фрагмента при диктовке"
        case "insert.pasteboard_read_ms": "Вставка через буфер обмена: ожидание"
        case "dictation.live_chunks": "Фрагментов вставлено во время речи"
        case "dictation.live_divergences": "Расхождения вставки во время речи"
        case "dictation.live_divergence_corrected": "Расхождения исправлены на месте"
        case "dictation.readback_corrected":
            "Текст исправлен после диктовки"
        case "dictation.vocab_learned":
            "Пары добавлены в словарь по исправлениям"
        case "dictation.partial_ms": "Частичная гипотеза: расчёт"
        case "dictation.speculation_ms": "Упреждающее распознавание хвоста"
        case "dictation.speculative_hit": "Упреждающий хвост пригодился"
        case "dictation.turn_ms": "Конец фразы: решение"
        case "dictation.turn_commit": "Конец фразы распознан"
        case "smart_turn.frontend_ms": "Конец фразы: признаки звука"
        case "smart_turn.model_ms": "Конец фразы: модель"
        case "mic.engine_start_ms": "Запуск микрофона"
        case "mic.first_audio_ms": "Нажатие → первый звук (микрофон был выключен)"
        case "mic.cold_lost_ms": "Звук до первого сэмпла (не записан)"
        case "asr.encoder_ms": "Энкодер"
        case "asr.decode_ms": "Декодер"
        case "asr.decode_loop_ms": "Цикл декодера"
        case "asr.rnnt_deferred": "Отложенные шаги декодера"
        case "lid.identify_ms": "Определение языка"
        case "lid.cascade_short": "Язык определён по короткому отрывку"
        case "live.encoder_ms": "Субтитры: энкодер"
        case "live.decode_ms": "Субтитры: декодер"
        case "live.window_ms": "Субтитры: окно"
        case "live.hop_ms": "Субтитры: шаг"
        case "live.chunk_to_caption_ms": "Субтитры: звук → на экране"
        case "live.lid_ms": "Субтитры: определение языка"
        case "live.lid_speech_s": "Субтитры: речь до выбора языка"
        case "live.lid_switches": "Субтитры: смена языка"
        case "model.cpu_bridge": "Временная модель на процессоре"
        case "model.cpu_bridge_freed_mb":
            "Освобождено после временной модели, МБ"
        case "model.ane_ready_ms": "Подготовка для Neural Engine"
        case "model.ane_bridge_failed": "Neural Engine не подготовился"
        case "model.prewarm_ms": "Фоновая подготовка модели"
        case "model.prewarm_failed": "Фоновая подготовка не удалась"
        case "diarization.nemotron_step_ms": "Собеседники: шаг разметки"
        case "insert.accessibility": "Вставка через Универсальный доступ"
        case "insert.pasteboard": "Вставка через буфер обмена"
        case "insert.failed": "Вставка не удалась"
        case "mic.device_change": "Смена микрофона"
        case "mic.device_change_failed": "Новый микрофон не запустился"
        case "dictation.audio_s": "Длительность диктовки"
        case "calls.duration_s": "Длительность звонка"
        case "calls.post_s_per_audio_h":
            "Расшифровка после звонка на час звука"
        case let base where base.hasPrefix("error."):
            // The area (dictation, calls…) in the title; the error code is shown under it as the variant.
            "Ошибка: \(String(base.dropFirst("error.".count)))"
        default: key.base
        }
    }

    static func title(_ metric: Metric) -> String {
        switch metric {
        case .hotkeyLatency: "Нажатие клавиши → обработчик"
        case .firstBufferLatency: "Первый звук после нажатия"
        case .captureTail: "Хвост записи"
        case .asrTail: "Отпускание клавиши → распознано"
        case .postProcess: "Обработка текста"
        case .insert: "Вставка текста"
        case .endToEnd: "Отпускание клавиши → текст"
        case .asrSegment: "Распознавание фрагмента"
        case .asrRTFx: "Скорость распознавания"
        case .livePartialLatency: "Субтитры: задержка"
        case .modelLoad: "Загрузка модели"
        case .modelWarmup: "Прогрев модели"
        }
    }
}

#if DEBUG
/// The per-launch metrics snapshot as a file: developer settings → Диагностика «Экспортировать…» / «Скопировать», and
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
}
#endif
