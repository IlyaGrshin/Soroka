import Foundation
import Synchronization
import Testing
import SorokaCore
@testable import SorokaRouter

@Suite struct RouterTests {
    let tmp = TemporaryDirectory("router")

    static func choice(_ model: String, files: [String]? = nil, _ parameters: [String: String] = [:]) -> ModelChoice {
        ModelChoice(model: model, engine: model, variant: "v", compute: .ane, files: files ?? ["\(model).mlmodelc"],
                    parameters: parameters)
    }

    let table = RoutingTable(cells: [
        RoutingCell(task: .dictation, language: .ru, condition: .normal,
                    choices: [choice("rnnt_pal6", ["partialHop": "0.32"]), choice("ctc_fp16"), choice("ultra")]),
        RoutingCell(task: .dictation, language: .ru, condition: .hot,
                    choices: [choice("rnnt_pal6", ["streamingPartials": "false"]), choice("ctc_fp16")]),
        RoutingCell(task: .dictation, language: .ru, condition: .lowMemory, choices: [choice("ctc_int8")]),
        RoutingCell(task: .dictation, language: .en, condition: .normal, choices: [choice("unified_pal6"), choice("ultra")]),
        RoutingCell(task: .vad, language: .auto, condition: .normal,
                    choices: [choice("silero"), choice("energy", files: [])]),
        RoutingCell(task: .speakersOffline, language: .auto, condition: .normal, choices: [choice("nemotron_offline")]),
        RoutingCell(task: .speakersOffline, language: .auto, condition: .lowMemory, choices: [choice("nemotron_pal6")]),
    ])

    func router(_ installed: Set<String>) -> ModelRouter {
        ModelRouter(table: table, availability: InstalledModels(installed))
    }

    @Test func picksPrimaryWhenInstalled() {
        let r = router(["rnnt_pal6", "ctc_fp16", "ultra"]).route(task: .dictation, language: .ru)
        #expect(r?.choice.model == "rnnt_pal6")
        #expect(r?.choice.string("partialHop") == "0.32")
        #expect(r?.isFallback == false)
    }

    @Test func fallsBackToFirstInstalled() {
        let r = router(["ultra"]).route(task: .dictation, language: .ru)
        #expect(r?.choice.model == "ultra")
        #expect(r?.rank == 2)
        #expect(r?.isFallback == true)
        #expect(router([]).route(task: .dictation, language: .ru) == nil)
    }

    @Test func conditionCellWins() {
        let all = router(["rnnt_pal6", "ctc_fp16", "ultra", "ctc_int8"])
        #expect(all.route(task: .dictation, language: .ru, conditions: [.hot])?.choice.bool("streamingPartials") == false)
        #expect(all.route(task: .dictation, language: .ru, conditions: [.hot])?.cellCondition == .hot)
        // lowMemory is more constraining than hot.
        #expect(all.route(task: .dictation, language: .ru, conditions: [.hot, .lowMemory])?.choice.model == "ctc_int8")
        // No lowPower cell → normal.
        #expect(all.route(task: .dictation, language: .ru, conditions: [.lowPower])?.cellCondition == .normal)
    }

    @Test func conditionCellWithNothingInstalledFallsBackToNormal() {
        let r = router(["rnnt_pal6"]).route(task: .dictation, language: .ru, conditions: [.lowMemory])
        #expect(r?.choice.model == "rnnt_pal6")
        #expect(r?.cellCondition == .normal)
        let offline = router(["nemotron_offline"]).route(task: .speakersOffline, conditions: [.lowMemory])
        #expect(offline?.choice.model == "nemotron_offline")
        #expect(router(["nemotron_offline", "nemotron_pal6"]).route(task: .speakersOffline, conditions: [.lowMemory])?
            .choice.model == "nemotron_pal6")
    }

    @Test func languageLookup() {
        let r = router(["rnnt_pal6", "unified_pal6", "silero"])
        #expect(r.route(task: .dictation, language: .en)?.choice.model == "unified_pal6")
        // auto on a recognition task → the RU cell first.
        #expect(r.route(task: .dictation, language: .auto)?.choice.model == "rnnt_pal6")
        // language-independent task: the auto cell answers ru/en requests.
        #expect(r.route(task: .vad, language: .ru)?.choice.model == "silero")
        #expect(RouteLanguage(Language.en) == .en)
        #expect(RouteLanguage(nil) == .auto)
        #expect(RouteLanguage(setting: "whatever") == .auto)
    }

    @Test func builtinChoiceIsAlwaysInstalled() {
        let r = router([]).route(task: .vad, language: .auto)
        #expect(r?.choice.model == "energy")
    }

    @Test func fileAvailability() throws {
        let root = tmp.url
        try FileManager.default.createDirectory(at: root.appending(path: "a"), withIntermediateDirectories: true)
        try Data().write(to: root.appending(path: "a/m.mlmodelc"))
        let availability = FileModelAvailability(root: root)
        #expect(availability.isInstalled(Self.choice("m", files: ["a/m.mlmodelc"])))
        #expect(!availability.isInstalled(Self.choice("m", files: ["a/m.mlmodelc", "a/missing.f32"])))
        #expect(availability.isInstalled(Self.choice("builtin", files: [])))
    }

    @Test func activeRoutesCoverEveryTaskLanguage() {
        let routes = router(["rnnt_pal6", "silero"]).activeRoutes()
        #expect(routes.map { "\($0.task.rawValue)/\($0.language.rawValue)" }
            == ["dictation/ru", "dictation/en", "speakers.offline/auto", "vad/auto"])
        #expect(routes.first { $0.task == .dictation && $0.language == .en }?.route == nil)
    }

    @Test func watchEmitsOnlyWhenTheModelChanges() async {
        let r = router(["rnnt_pal6", "ctc_fp16", "ctc_int8"])
        let (conditions, input) = AsyncStream.makeStream(of: Set<RouteCondition>.self)
        for c: Set<RouteCondition> in [[], [.lowPower], [.lowMemory], [.lowMemory, .hot], []] { input.yield(c) }
        input.finish()
        var models: [String?] = []
        for await route in r.watch(task: .dictation, language: .ru, conditions: conditions) {
            models.append(route?.choice.model)
        }
        // [] and [.lowPower] → same normal choice (one value); lowMemory → ctc_int8; back to normal.
        #expect(models == ["rnnt_pal6", "ctc_int8", "rnnt_pal6"])
    }

    // MARK: - Conditions

    @Test func runtimeConditionsMapping() {
        #expect(RuntimeConditions().active.isEmpty)
        #expect(RuntimeConditions(onBattery: true).active == [.lowPower])
        #expect(RuntimeConditions(lowPowerMode: true).active == [.lowPower])
        #expect(RuntimeConditions(thermal: .fair).active.isEmpty)
        #expect(RuntimeConditions(thermal: .serious).active == [.hot])
        #expect(RuntimeConditions(thermal: .critical, memory: .warning).active == [.hot, .lowMemory])
        #expect(RuntimeConditions(forced: [.hot, .normal]).active == [.hot])
    }

    @Test func hysteresisHoldsClearedConditions() {
        var h = ConditionHysteresis(recovery: 60)
        #expect(h.update([.hot], now: 0) == [.hot])
        #expect(h.update([], now: 30) == [.hot])
        #expect(h.nextExpiry(raw: []) == 60)
        #expect(h.update([], now: 61).isEmpty)
        #expect(h.update([.lowMemory], now: 62) == [.lowMemory])
    }

    @Test func monitorPublishesChanges() async {
        let raw = Mutex(RuntimeConditions())
        let now = Mutex(0.0)
        let monitor = ConditionMonitor(recovery: 10, observe: false,
                                       sampler: { memory in var c = raw.withLock { $0 }; c.memory = memory; return c },
                                       clock: { now.withLock { $0 } })
        var updates = monitor.updates().makeAsyncIterator()
        #expect(await updates.next() == [])
        raw.withLock { $0.thermal = .serious }
        monitor.refresh()
        #expect(await updates.next() == [.hot])
        monitor.memoryPressureChanged(.critical)
        #expect(await updates.next() == [.hot, .lowMemory])
        #expect(monitor.snapshot.memory == .critical)
        // Cleared conditions are held for `recovery` seconds.
        raw.withLock { $0.thermal = .nominal }
        monitor.memoryPressureChanged(.normal)
        #expect(monitor.conditions == [.hot, .lowMemory])
        now.withLock { $0 = 11 }
        monitor.refresh()
        #expect(await updates.next() == [])
    }

    @Test func liveMonitorSamplesThisMac() {
        let monitor = ConditionMonitor()
        // Whatever the machine state, the published conditions are what the sample implies (no hysteresis yet).
        #expect(monitor.conditions == monitor.snapshot.active)
    }

    // MARK: - Shipped table

    @Test func bundledTableIsCompleteAndMatchesTheApp() throws {
        let table = try RoutingTable.bundled()
        for task in RouteTask.allCases {
            #expect(table.cells.contains { $0.task == task }, "no cell for \(task)")
        }
        for cell in table.cells {
            #expect(!cell.choices.isEmpty, "\(cell.task)/\(cell.language)/\(cell.condition)")
            #expect(cell.evidence?.summary.isEmpty == false)
        }
        for language in [RouteLanguage.ru, .en] {
            for task in [RouteTask.dictation, .captions, .postCall] {
                for condition in RouteCondition.allCases {
                    #expect(table.cell(task, language, condition) != nil, "\(task)/\(language)/\(condition)")
                }
            }
        }
        let everything = ModelRouter(table: table, availability: InstalledModels(Set(table.cells.flatMap { $0.choices.map(\.model) })))
        #expect(everything.route(task: .dictation, language: .ru)?.choice.model == "gigaam_v3_e2e_rnnt_pal6")
        #expect(everything.route(task: .captions, language: .en)?.choice.string("latency") == "560ms")
        #expect(everything.route(task: .captions, language: .ru)?.choice.double("hop") == 0.32)
        #expect(everything.route(task: .captions, language: .ru, conditions: [.hot])?.choice.double("hop") == 0.64)
        #expect(everything.route(task: .speakersLive)?.choice.model == "nemotron_diar_very_low_pal6")
        #expect(everything.route(task: .speakersOffline)?.choice.model == "nemotron_diar_very_low_pal6")
        #expect(everything.route(task: .speakersOffline)?.choice.double("bridge") == 1.0)
        #expect(everything.route(task: .speakersOffline, conditions: [.lowMemory])?.choice.model == "nemotron_diar_very_low_pal6")
        #expect(everything.route(task: .vad, language: .ru)?.choice.engine == "silero_vad")
        // Every language has a dictation route; English prefers the large model, the small one is its fallback.
        for language in Language.allCases {
            for condition in RouteCondition.allCases {
                #expect(table.cell(.dictation, RouteLanguage(language), condition) != nil, "\(language)/\(condition)")
            }
        }
        #expect(everything.route(task: .dictation, language: .en)?.choice.engine == "parakeet_unified_en")
        let compact = ModelRouter(table: table, availability: InstalledModels(["tinyasr_ru", "tinyasr_en", "tinyasr_uk"]))
        #expect(compact.route(task: .dictation, language: .en)?.choice.string("language") == "en")
        #expect(compact.route(task: .dictation, language: .uk)?.choice.string("language") == "uk")
        #expect(compact.route(task: .dictation, language: .ru)?.choice.string("language") == "ru")
        #expect(everything.route(task: .dictation, language: .ru)?.choice.engine == "gigaam_v3_e2e_rnnt")
        // Nothing installed: built-in fallbacks only.
        let nothing = ModelRouter(table: table, availability: InstalledModels([]))
        #expect(nothing.route(task: .vad)?.choice.engine == "energy_vad")
        #expect(nothing.route(task: .endOfTurn)?.choice.engine == "pause")
        #expect(nothing.route(task: .dictation, language: .ru) == nil)
    }

    @Test func everyLanguageHasARouteLanguage() {
        #expect(Set(Language.allCases.map(\.rawValue)) == Set(RouteLanguage.allCases.map(\.rawValue)).subtracting(["auto"]))
    }
}
