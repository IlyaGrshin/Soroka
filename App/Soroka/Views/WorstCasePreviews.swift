#if DEBUG
import SorokaAudio
import SorokaCalls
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

    /// 12 remote speakers + me: palette (8 colours) wraps, chips overflow, names of every shape.
    static let speakerNames: [String: String] = [
        "me": "Александра Вишневская-Ковальчик (руководитель направления)",
        "remote0": "Jo",
        "remote1": "Bartholomew Fitzgerald-Montgomery III, Northwind Industries Holdings",
        "remote2": "李小龍",
        "remote3": "محمد عبد الرحمن",
        "remote4": "👩‍💻 Аня",
        "remote5": "Я",
        "remote6": "Nguyễn Thị Minh Khai",
        "remote7": "Ольга",
        // remote8…remote11: default labels («Собеседник 9» … «Собеседник 12»)
    ]

    static let texts = [
        "Ок.",
        "Смотри ссылку \(longURL) там всё есть",
        longWord + " — вот так это слово выглядит в протоколе.",
        "مرحبا، هل تسمعني؟ نعم، كل شيء واضح. سنناقش التقرير الربع سنوي اليوم.",
        "我们今天讨论第三季度的报告，然后决定下一步的计划。好的，没问题。",
        "Отлично 👍🏻🎉🔥 договорились, до пятницы! 👨‍👩‍👧‍👦",
        "Bitte die Datenschutzgrundverordnungskonformitätsprüfung bis Freitag abschließen.",
        String(repeating: "Это очень длинная реплика без пауз, человек говорит и говорит не останавливаясь. ", count: 25),
    ]

    /// 10-hour call, 12 speakers + me, every text shape, a title that is a whole sentence.
    static let call: CallTranscript = {
        var segments: [TranscriptSegment] = []
        var t = 0.0
        for i in 0..<240 {
            let speaker: Speaker = i % 13 == 0 ? .me : .remote((i % 13) - 1)
            let text = texts[i % texts.count]
            segments.append(TranscriptSegment(speaker: speaker, start: t, end: t + 4, text: text))
            t += 36_000 / 240
        }
        return CallTranscript(
            startedAt: Calendar.current.date(byAdding: .hour, value: -11, to: .now)!, duration: 36_000 - 0.4,
            app: "Microsoft Teams (work or school) — Northwind Industries Holdings", language: .ru, engine: "preview",
            segments: segments,
            title: "Еженедельная синхронизация команды разработки, дизайна и маркетинга по квартальному отчёту для совета директоров",
            speakerNames: speakerNames)
    }()

    static let emptyCall = CallTranscript(
        startedAt: .now.addingTimeInterval(-60), duration: 0.4, app: nil, language: nil, engine: "preview", segments: [])

    static let oneLetter = CallTranscript(
        startedAt: .now.addingTimeInterval(-3600), duration: 59.6, app: "Z", language: .en, engine: "preview",
        segments: [TranscriptSegment(speaker: .remote(0), start: 0, end: 1, text: "A")],
        summary: String(repeating: "Решили перенести релиз на следующую неделю и подготовить отчёт для клиента. ", count: 12)
            + longWord,
        title: "Я", speakerNames: ["remote0": "Q"])

    static let rtlTitle = CallTranscript(
        startedAt: .now.addingTimeInterval(-7200), duration: 3 * 3600, app: "واتساب", language: .ru, engine: "preview",
        segments: [TranscriptSegment(speaker: .remote(3), start: 0, end: 2, text: texts[3])],
        title: "اجتماع الفريق الأسبوعي حول التقرير", speakerNames: speakerNames)

    static let cjkTitle = CallTranscript(
        startedAt: .now.addingTimeInterval(-9000), duration: 12, app: "微信", language: .ru, engine: "preview",
        segments: [TranscriptSegment(speaker: .remote(2), start: 0, end: 2, text: texts[4])],
        title: "🎉🎉🎉 季度报告讨论会 🎉🎉🎉", speakerNames: speakerNames)

    static let unbrokenTitle = CallTranscript(
        startedAt: .now.addingTimeInterval(-10000), duration: 1800, app: "com.microsoft.teams2", language: .ru,
        engine: "preview", segments: [TranscriptSegment(speaker: .me, start: 0, end: 2, text: longURL)],
        title: longWord)

    /// 9999 calls over ~3 years: the first rows carry the worst cases.
    static let manyCalls: [CallTranscript] = {
        let head = [call, emptyCall, oneLetter, rtlTitle, cjkTitle, unbrokenTitle]
        let filler = (0..<(9999 - head.count)).map { i in
            CallTranscript(startedAt: .now.addingTimeInterval(-Double(i) * 9_000 - 20_000), duration: Double(i % 7200),
                           app: i % 2 == 0 ? "Zoom" : "Телемост", language: .ru, engine: "preview",
                           segments: [TranscriptSegment(speaker: .remote(i % 9), start: 0, end: 1, text: "…")])
        }
        return head + filler
    }()

    static func library(_ calls: [CallTranscript]) -> CallLibrary {
        CallLibrary(transcripts: calls, hits: [], search: { _ in },
                    load: { id in calls.first { $0.id == id }! }, save: { _ in }, delete: { _ in })
    }

    static func detail(_ t: CallTranscript) -> some View {
        CallDetailView(call: t, jumpTo: nil, library: library([t]), onDelete: {}, onError: { _, _ in })
    }
}

// MARK: Calls

#Preview("WC 0 · 9999 звонков, мин. окно 720") {
    CallsBrowser(library: WorstCase.library(WorstCase.manyCalls), selection: CallSelection(id: WorstCase.call.id))
        .frame(width: 720, height: 560)
}

#Preview("WC 1 · Карточка 10 ч, 13 участников, 480") {
    NavigationStack { WorstCase.detail(WorstCase.call) }.frame(width: 480, height: 900)
}

#Preview("WC 2 · Карточка 10 ч, 760") {
    NavigationStack { WorstCase.detail(WorstCase.call) }.frame(width: 760, height: 900)
}

#Preview("WC 3 · Пустой звонок") {
    NavigationStack { WorstCase.detail(WorstCase.emptyCall) }.frame(width: 480, height: 600)
}

#Preview("WC 4 · Однобуквенный + длинное резюме") {
    NavigationStack { WorstCase.detail(WorstCase.oneLetter) }.frame(width: 480, height: 800)
}

#Preview("WC 5 · Переименование, поиск") {
    VStack(alignment: .leading, spacing: 16) {
        SpeakerRenameForm(speaker: .remote(11), name: WorstCase.speakerNames["remote1"]!, renamed: true, onRename: { _ in },
                          nameTaken: { WorstCase.call.speaker(named: $0, other: .remote(11)).map(WorstCase.call.name(of:)) })
        // Duplicate name: the hint replaces the footnote, «Готово» is disabled.
        SpeakerRenameForm(speaker: .remote(11), name: "ольга", renamed: true, onRename: { _ in },
                          nameTaken: { WorstCase.call.speaker(named: $0, other: .remote(11)).map(WorstCase.call.name(of:)) })
        Divider()
        SearchHitRow(hit: CallIndex.Hit(callID: UUID(), speaker: WorstCase.speakerNames["remote1"]!, start: 35_999,
                                        snippet: "…\(WorstCase.longWord) [\(WorstCase.longWord)] …"))
            .frame(width: 240)
        Divider()
        FindBar(query: .constant(WorstCase.longWord), focused: FocusState<Bool>().projectedValue, count: 12_345, current: 12_344,
                onNext: {}, onPrevious: {}, onClose: {})
            .frame(width: 440)
        CallRow(call: WorstCase.call).frame(width: 240)
        CallRow(call: WorstCase.unbrokenTitle).frame(width: 240)
        CallRow(call: WorstCase.rtlTitle).frame(width: 240)
    }
    .padding()
    .frame(width: 480)
}

#Preview("WC 14 · Реплики (TurnView) 424") {
    let t = WorstCase.call
    ScrollView {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(t.turns.prefix(14).enumerated()), id: \.offset) { i, s in
                TurnView(row: TurnRow(id: i, speaker: s.speaker, start: s.start + 35_000 * Double(i % 2), text: s.text),
                         name: t.name(of: s.speaker), query: i == 2 ? "Донау" : nil, currentOccurrence: 0,
                         flashed: false, onRename: { _ in }, nameTaken: { _ in nil })
            }
        }
        .padding(.horizontal, 28)
    }
    .frame(width: 480, height: 1400)
}

// MARK: Captions

@MainActor
private func worstCaptions() -> CaptionsModel {
    let m = CaptionsModel()
    for (i, text) in WorstCase.texts.prefix(6).enumerated() {
        m.startLine(speaker: [11, 3, 2, 8, 0, 9][i])
        m.appendCommitted(text)
    }
    m.startLine(speaker: 11)
    m.appendCommitted(WorstCase.longWord + WorstCase.longWord)
    m.volatile = " " + WorstCase.longURL
    m.clickThrough = false
    return m
}

#Preview("WC 6 · Субтитры, мин. размер 360×104") {
    CaptionsView(model: worstCaptions())
        .frame(width: 360, height: 104)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(30)
}

#Preview("WC 7 · Субтитры 720×150") {
    CaptionsView(model: worstCaptions())
        .frame(width: 720, height: 150)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(30)
}

// MARK: Menu bar

@MainActor
private func worstMenu(_ phase: CallController.Phase, detected: CallDetector.ActiveCall? = nil) -> some View {
    let model = AppModel(autoStart: false)
    model.phase = .failed("The operation couldn’t be completed. (com.apple.coreaudio.avfaudio error -10868: kAudioUnitErr_FormatNotSupported)")
    model.lastText = WorstCase.longURL + " " + WorstCase.longWord + " " + WorstCase.texts[7]
    model.lastLatencyMs = 123_456.7
    let calls = CallController()
    calls.phase = phase
    calls.detected = detected
    // MenuBarExtra(.window) sizes the window to the ideal height.
    return MenuBarView().environment(model).environment(calls).fixedSize(horizontal: false, vertical: true)
}

#Preview("WC 8 · Меню: запись, длинное приложение") {
    worstMenu(.recording(app: "Microsoft Teams (work or school) — Northwind Industries Holdings"))
}

#Preview("WC 9 · Меню: обнаружен звонок (нет процесса)") {
    worstMenu(.idle, detected: CallDetector.ActiveCall(bundleID: "com.microsoft.teams2.notificationcenter", pid: 999_999))
}

#Preview("WC 10 · Меню: ошибка звонка") {
    worstMenu(.failed("Не удалось начать запись: The operation couldn’t be completed. (OSStatus error 560557684 — '!int', kAudioHardwareIllegalOperationError). Попробуйте ещё раз."))
}

#Preview("WC 11 · Меню: субтитры, RTL-приложение") {
    worstMenu(.captioning(app: "واتساب للأعمال — مكالمة الفريق"))
}

// MARK: Progress and numbers

#Preview("WC 12 · Прогресс: огромные/нулевые/отрицательные") {
    let huge = PostCallStatus(stage: .recognizing(.en, done: 98_765, total: 123_456), audioSeconds: 36_000,
                              startedAt: .now.addingTimeInterval(-40_000), fraction: 1.7, passFraction: 0.5,
                              passStartedAt: .now.addingTimeInterval(-39_000), expectedTotal: 1_000_000)
    let zero = PostCallStatus(stage: .identifying(done: 0, total: 0), audioSeconds: 0, startedAt: .now.addingTimeInterval(5),
                              fraction: -0.2, expectedTotal: 0)
    VStack(alignment: .leading, spacing: 16) {
        SetupProgressBadge(reading: .init(stage: .downloading(current: 9_999, count: 10_000), fraction: 0.999,
                                          remaining: 9_999_999, overdue: false))
            .frame(width: 298)
        SetupProgressBadge(reading: .init(stage: .preparing, fraction: -1, remaining: -30, overdue: false))
            .frame(width: 298)
        SetupProgressBadge(reading: .init(stage: .preparing, fraction: 1.5, remaining: 0, overdue: true))
            .frame(width: 298)
        BackgroundPreparationLine(background: .init(remaining: 86_400 * 3, overdue: false, onlyDictation: false))
            .frame(width: 298)
        Divider()
        PostCallProgressView(status: huge, compact: true).frame(width: 298)
        PostCallProgressView(status: zero, compact: true).frame(width: 298)
        PostCallProgressView(status: huge).frame(width: 496)
        Divider()
        ModelPreparationOverall(summary: .init(fraction: 0.3, remaining: 86_400 * 3, overdue: false,
                                               readyCount: 1_234, total: 98_765, bridgedOnly: false), dictationWorks: true)
            .frame(width: 520)
    }
    .padding()
}

#Preview("WC 13 · Форматирование чисел") {
    let seconds: [Double] = [0, 0.4, 0.6, 59.4, 59.6, 3599.6, 36_000, 360_000, -5]
    let bytes: [Int64] = [0, 1, -1_048_576, 999_999_999, 1_099_511_627_776 * 3]
    Form {
        Section("TimeFormat.duration / clock" as String) {
            ForEach(seconds, id: \.self) { s in
                LabeledContent(String(s)) { Text(verbatim: "\(TimeFormat.duration(s))  |  \(TimeFormat.clock(s))") }
            }
        }
        Section("ApproxDuration.text / spent / elapsed" as String) {
            ForEach(seconds, id: \.self) { s in
                LabeledContent(String(s)) {
                    Text(verbatim: "\(ApproxDuration.text(s))  |  \(ApproxDuration.spent(s))  |  \(ApproxDuration.elapsed(s))")
                }
            }
        }
        Section("fileSize / callCount" as String) {
            ForEach(bytes, id: \.self) { b in LabeledContent(String(b)) { Text(verbatim: b.fileSize) } }
            ForEach([0, 1, 2, 5, 11, 21, 101, 9999], id: \.self) { n in
                LabeledContent(String(n)) { Text(verbatim: CallsBrowser.callCount(n)) }
            }
        }
    }
    .formStyle(.grouped)
    .frame(width: 560, height: 900)
}
#endif

#if DEBUG
#Preview("WC 15 · Реалистичный прогресс в меню (298)") {
    let status = PostCallStatus(stage: .recognizing(.ru, done: 140, total: 1_234), audioSeconds: 5_400,
                                startedAt: .now.addingTimeInterval(-25), fraction: 0.3, passFraction: 0.1,
                                passStartedAt: .now.addingTimeInterval(-15), expectedTotal: 75)
    VStack(alignment: .leading, spacing: 16) {
        PostCallProgressView(status: status, compact: true)
        PostCallProgressView(status: .init(stage: .diarizing, audioSeconds: 600, startedAt: .now.addingTimeInterval(-3),
                                           fraction: 0.05, expectedTotal: 12), compact: true)
        SetupProgressBadge(reading: WorstCase.setup(.downloading(current: 2, count: 3), done: 0.4))
        SetupProgressBadge(reading: WorstCase.setup(.preparing, done: 1, preparing: 30))
        BackgroundPreparationLine(background: .init(remaining: 240, overdue: false, onlyDictation: false))
    }
    .frame(width: 298)
    .padding(16)
}
#endif

#if DEBUG
#Preview("WC 16 · 4 собеседника без имён, 480") {
    let t = CallTranscript(startedAt: .now.addingTimeInterval(-4000), duration: 1800, app: "Zoom", language: .ru,
                           engine: "preview",
                           segments: [Speaker.me, .remote(0), .remote(1), .remote(2), .remote(3)].enumerated().map {
                               TranscriptSegment(speaker: $0.element, start: Double($0.offset) * 5, end: Double($0.offset) * 5 + 3,
                                                 text: "Реплика")
                           },
                           title: "Планёрка")
    NavigationStack { WorstCase.detail(t) }.frame(width: 480, height: 420)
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
        ("ready + calls in background", setup(.ready, done: 1, ready: true,
                                              background: .init(remaining: 230, overdue: false, onlyDictation: false))),
        ("ready, only dictation speeding up", setup(.ready, done: 1, ready: true,
                                                    background: .init(remaining: 50, overdue: false, onlyDictation: true))),
        ("ready, background overdue", setup(.ready, done: 1, ready: true,
                                            background: .init(remaining: 0, overdue: true, onlyDictation: false))),
        ("download failed", setup(.downloadFailed("The network connection was lost."), done: 0.62)),
        ("dictation failed", setup(.dictationFailed(
            "The operation couldn’t be completed. (com.apple.CoreAI error 12: the Neural Engine compiler service exited)"),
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
