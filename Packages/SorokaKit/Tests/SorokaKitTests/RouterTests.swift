import Testing
import SorokaCore
@testable import SorokaRouter

@Suite struct RouterTests {
    let table = RoutingTable(routes: [
        Route(task: .dictation, language: .ru, latency: .interactive,
              engine: "gigaam_v3_e2e_ctc@coreai:int8", fallbacks: ["gigaam_v3_e2e_ctc@coreai:int4"]),
    ])

    @Test func picksPrimaryWhenInstalled() {
        let router = ModelRouter(table: table)
        let r = router.resolve(.init(task: .dictation, language: .ru, latency: .interactive),
                               installed: ["gigaam_v3_e2e_ctc@coreai:int8", "gigaam_v3_e2e_ctc@coreai:int4"])
        #expect(r?.engine == "gigaam_v3_e2e_ctc@coreai:int8")
    }

    @Test func prefersLightestUnderMemoryPressure() {
        let router = ModelRouter(table: table)
        let r = router.resolve(.init(task: .dictation, language: .ru, latency: .interactive, underMemoryPressure: true),
                               installed: ["gigaam_v3_e2e_ctc@coreai:int8", "gigaam_v3_e2e_ctc@coreai:int4"])
        #expect(r?.engine == "gigaam_v3_e2e_ctc@coreai:int4")
    }

    @Test func fallsBackWhenPrimaryMissing() {
        let router = ModelRouter(table: table)
        let r = router.resolve(.init(task: .dictation, language: .ru, latency: .interactive),
                               installed: ["gigaam_v3_e2e_ctc@coreai:int4"])
        #expect(r?.engine == "gigaam_v3_e2e_ctc@coreai:int4")
        #expect(router.resolve(.init(task: .liveCaptions, language: .en, latency: .streaming), installed: []) == nil)
    }
}
