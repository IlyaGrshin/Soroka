#if DEBUG
import SorokaCore
import SorokaDelivery
import SwiftUI

// Worst-case data for the UI (break-ui). Preview-only: nothing here ships.
// Render each preview in «ru» and «en» (canvas language / RenderPreview localization override): `String(localized:)`
// follows the process language, not `.environment(\.locale)`.

@MainActor
enum WorstCase {
    static let longWord = "Донауфертрансформаторенраспределительнаяподстанциямодернизацияотчётности"
    static let longURL = "https://northwind-industries-holdings.example.com/projects/q3-2026/roadmap/final-final-v12.pdf"

    static let longDictation = String(repeating: "Это очень длинная реплика без пауз, человек говорит и говорит не останавливаясь. ", count: 25)
}

// MARK: Menu bar

#Preview("WC 8 · Меню: ошибка, длинный текст") {
    let model = AppModel(autoStart: false)
    model.phase = .failed("The operation couldn’t be completed. (com.apple.coreaudio.avfaudio error -10868: kAudioUnitErr_FormatNotSupported)")
    model.lastText = WorstCase.longURL + " " + WorstCase.longWord + " " + WorstCase.longDictation
    model.lastLatencyMs = 123_456.7
    // MenuBarExtra(.window) sizes the window to the ideal height.
    return MenuBarView().environment(model).fixedSize(horizontal: false, vertical: true)
}

// MARK: Progress and numbers

#Preview("WC 12 · Прогресс: огромные/нулевые/отрицательные") {
    VStack(alignment: .leading, spacing: 16) {
        SetupProgressBadge(reading: .init(stage: .downloading(current: 9_999, count: 10_000), fraction: 0.999,
                                          remaining: 9_999_999, overdue: false))
            .frame(width: 298)
        SetupProgressBadge(reading: .init(stage: .preparing, fraction: -1, remaining: -30, overdue: false))
            .frame(width: 298)
        SetupProgressBadge(reading: .init(stage: .preparing, fraction: 1.5, remaining: 0, overdue: true))
            .frame(width: 298)
        BackgroundPreparationLine(background: .init(remaining: 86_400 * 3, overdue: false))
            .frame(width: 298)
        Divider()
        ModelPreparationOverall(summary: .init(fraction: 0.3, remaining: 86_400 * 3, overdue: false,
                                               readyCount: 1_234, total: 98_765), dictationWorks: true)
            .frame(width: 520)
    }
    .padding()
}

#Preview("WC 13 · Форматирование чисел") {
    let seconds: [Double] = [0, 0.4, 0.6, 59.4, 59.6, 3599.6, 36_000, 360_000, -5]
    let bytes: [Int64] = [0, 1, -1_048_576, 999_999_999, 1_099_511_627_776 * 3]
    Form {
        Section("ApproxDuration.text / spent / elapsed" as String) {
            ForEach(seconds, id: \.self) { s in
                LabeledContent(String(s)) {
                    Text(verbatim: "\(ApproxDuration.text(s))  |  \(ApproxDuration.spent(s))  |  \(ApproxDuration.elapsed(s))")
                }
            }
        }
        Section("fileSize" as String) {
            ForEach(bytes, id: \.self) { b in LabeledContent(String(b)) { Text(verbatim: b.fileSize) } }
        }
    }
    .formStyle(.grouped)
    .frame(width: 560, height: 900)
}
#endif

#if DEBUG
#Preview("WC 15 · Реалистичный прогресс в меню (298)") {
    VStack(alignment: .leading, spacing: 16) {
        SetupProgressBadge(reading: WorstCase.setup(.downloading(current: 2, count: 3), done: 0.4))
        SetupProgressBadge(reading: WorstCase.setup(.preparing, done: 1, preparing: 30))
        BackgroundPreparationLine(background: .init(remaining: 240, overdue: false))
    }
    .frame(width: 298)
    .padding(16)
}
#endif

#if DEBUG
// MARK: Languages (model delivery states)

@MainActor
private func worstLanguages(_ delivery: ModelDelivery) -> some View {
    Form { LanguagePacksSection(delivery: delivery, showsManagement: true) }
        .formStyle(.grouped)
        .frame(width: 560, height: 640)
        .environment(AppModel(autoStart: false))
}

@MainActor
private var packIDs: [String] { ModelLocator.catalog.packs.map(\.id) }

#Preview("WC 17 · Языки: ошибка загрузки") {
    worstLanguages(.preview(
        activity: .failed("The network connection was lost. (NSURLErrorDomain error -1005; https://models.example.com/packs/gigaam_v3_e2e_rnnt_fp16_ane-2026.10.06.aar)"),
        stages: packIDs.first.map { [$0: .downloading] } ?? [:],
        progress: packIDs.first.map { [$0: DownloadProgress(packID: $0, receivedBytes: 0, totalBytes: 0, bytesPerSecond: 0)] } ?? [:],
        freeBytes: 0))
}

#Preview("WC 18 · Языки: пауза") {
    let ids = packIDs
    return worstLanguages(.preview(
        activity: .paused,
        stages: Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($0.element, $0.offset == 0 ? .downloading : .waiting) }),
        progress: ids.first.map { [$0: DownloadProgress(packID: $0, receivedBytes: 987_654_321, totalBytes: 1_234_567_890, bytesPerSecond: 0)] }
            ?? [:],
        freeBytes: 1_099_511_627_776 * 3))
}

#Preview("WC 19 · Языки: огромное ETA, повтор") {
    let ids = packIDs
    return worstLanguages(.preview(
        activity: .running,
        stages: Dictionary(uniqueKeysWithValues: ids.enumerated().map {
            ($0.element, $0.offset == 0 ? .downloading : $0.offset == 1 ? .extracting : .waiting)
        }),
        progress: ids.first.map { [$0: DownloadProgress(packID: $0, receivedBytes: 12_345, totalBytes: 9_876_543_210, bytesPerSecond: 1_024)] }
            ?? [:],
        notice: "The request timed out. Повторная попытка 12 через 4 мин 59 с…",
        freeBytes: 123_456))
}
#endif

#if DEBUG
// MARK: Setup: one bar from the download to «Диктовка готова»

extension WorstCase {
    /// A reading computed by the real math: the first run measured on M4 (core 102 MB, ru 176 MB, en 621 MB at
    /// ~22 MB/s, dictation on the CPU bridge after ≈ 8 s). `done` = share of the bytes downloaded.
    static func setup(_ stage: SetupReading.Stage, done: Double, preparing elapsed: Double? = nil, ready: Bool = false,
                      background: SetupReading.Background? = nil) -> SetupReading {
        let total: Int64 = 899_000_000
        let wait = SetupWait(downloadTotalBytes: total, downloadDoneBytes: Int64(Double(total) * done),
                             bytesPerSecond: 22_000_000, preparationEstimate: 8, preparationElapsed: elapsed,
                             dictationReady: ready)
        var meter = SetupMeter()
        return SetupReading(stage: stage, fraction: ready ? 1 : meter.show(wait), remaining: wait.remaining,
                            overdue: stage == .preparing && wait.overdue, background: background)
    }

    static let setupStates: [(String, SetupReading)] = [
        ("downloading", setup(.downloading(current: 1, count: 3), done: 0.08)),
        ("unpacking", setup(.unpacking(current: 3, count: 3), done: 1)),
        ("paused", setup(.paused(current: 2, count: 3), done: 0.31)),
        ("preparing", setup(.preparing, done: 1, preparing: 3)),
        ("overdue", setup(.preparing, done: 1, preparing: 95)),
        ("ready, preparing in background", setup(.ready, done: 1, ready: true,
                                              background: .init(remaining: 230, overdue: false))),
        ("ready, background overdue", setup(.ready, done: 1, ready: true,
                                            background: .init(remaining: 0, overdue: true))),
        ("download failed", setup(.downloadFailed("The network connection was lost."), done: 0.62)),
        ("dictation failed", setup(.dictationFailed(
            "The operation couldn’t be completed. (com.apple.CoreML error 0: the Neural Engine compiler service exited)"),
                                   done: 1, preparing: 40)),
        ("needs permissions", setup(.waitingForSetup, done: 1)),
    ]
}

#Preview("WC 20 · Установка: одна шкала (онбординг, 560)") {
    Form {
        ForEach(WorstCase.setupStates, id: \.0) { name, reading in
            Section(name as String) { SetupProgressContent(reading: reading) }
        }
    }
    .formStyle(.grouped)
    .frame(width: 560, height: 1500)
}

#Preview("WC 21 · Установка: меню и «Попробуйте» (298)") {
    VStack(alignment: .leading, spacing: 14) {
        ForEach(WorstCase.setupStates, id: \.0) { _, reading in
            if reading.isWaiting {
                SetupProgressBadge(reading: reading)
            } else if let background = reading.background {
                BackgroundPreparationLine(background: background)
            } else {
                SetupStatusLabel(state: .missing, text: reading.stage.text).font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Divider()
        }
    }
    .frame(width: 298)
    .padding(16)
}
#endif
