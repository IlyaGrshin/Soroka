import Foundation
import os
import SorokaAudio
import SorokaCore
import SorokaInference
import SorokaRouter

private let routingLog = Logger(subsystem: "com.grshn.soroka", category: "routing")

/// The app's model routing: `routing.json` (generated from the bench) + installed models (`ModelLocator`) + runtime
/// conditions (power, thermal state, memory pressure). One place decides which model serves dictation, captions,
/// post-call recognition, speakers, VAD and end of turn.
enum Routing {
    /// Empty table if the bundled one can't be read: every route is then nil and callers use their old defaults.
    static let table: RoutingTable = {
        do { return try RoutingTable.bundled() } catch {
            routingLog.error("routing.json unavailable: \(String(describing: error), privacy: .public)")
            return RoutingTable(cells: [])
        }
    }()
    static let router = ModelRouter(table: table, availability: PackModelAvailability())
    /// Dictation's own router: with a language's small model ticked, its installed large one no longer answers.
    static let dictationRouter = ModelRouter(table: table, availability: DictationModelAvailability())
    static let monitor = ConditionMonitor()

    /// Route for `task` under the current conditions.
    static func route(_ task: RouteTask, _ language: RouteLanguage = .auto) -> Route? {
        router.route(task: task, language: language, conditions: monitor.conditions)
    }

    /// Dictation: the language chosen in Settings, else (automatic, or its pack is missing) the first ticked one,
    /// Russian first, else any installed one. A pack can hold more languages than the user ticked.
    static func dictationRoute() -> Route? {
        let order = [DictationLanguage.current].compactMap { $0 } + DictationLanguage.ticked + Language.allCases
        return order.lazy.compactMap { dictationRoute($0) }.first
    }

    private static func dictationRoute(_ language: Language) -> Route? {
        dictationRouter.route(task: .dictation, language: RouteLanguage(language), conditions: monitor.conditions)
    }

    /// Ticked languages dictation can run in with the installed models.
    static var dictationLanguages: [Language] {
        DictationLanguage.ticked.filter { dictationRoute($0) != nil }
    }

    /// The choice's file, wherever it is installed (development link or downloaded pack).
    static func url(_ choice: ModelChoice, file index: Int = 0) -> URL {
        ModelLocator.resolve(choice.files[index]) ?? ModelLocator.modelsDirectory.appending(path: choice.files[index])
    }

    /// Directory of the choice's first file (engines that load a folder of assets).
    static func directory(_ choice: ModelChoice) -> URL { url(choice).deletingLastPathComponent() }

    static func computeUnit(_ choice: ModelChoice) -> ComputeUnit {
        switch choice.compute {
        case .ane: .neuralEngine
        case .cpu: .cpu
        case .gpu: .gpu
        }
    }

    /// Offline recognizer for a routed choice (not prepared).
    static func makeASR(_ choice: ModelChoice) throws -> any ASREngine {
        switch choice.engine {
        case "gigaam_v3_e2e_rnnt":
            return try makeRNNT(choice)
        case "parakeet_unified_en":
            return try makeParakeet(choice)
        case "tinyasr":
            guard let language = choice.string("language").flatMap(Language.init(rawValue:)) else { fallthrough }
            return TinyASREngine(modelURL: url(choice), language: language, vadURL: url(choice, file: 1))
        default:
            throw SorokaError.modelNotFound(String(localized: "движок \(choice.engine)", comment: "Detail in «Soroka can't find a model (…)»"))
        }
    }

    /// GigaAM e2e_rnnt with the Swift decoder weights (`stepDirectory`), if linked.
    static func makeRNNT(_ choice: ModelChoice) throws -> GigaAMRNNTEngine {
        try GigaAMRNNTEngine(directory: directory(choice), encoderUnit: computeUnit(choice),
                             stepDirectory: choice.string("stepDirectory").map { ModelLocator.resolve($0) ?? ModelLocator.modelsDirectory.appending(path: $0) })
    }

    /// Parakeet Unified EN (offline and streaming from one asset).
    static func makeParakeet(_ choice: ModelChoice) throws -> ParakeetEngine {
        try ParakeetEngine(modelURL: url(choice), quantization: choice.variant, encoderUnit: computeUnit(choice))
    }

    /// Silero (routed and installed: its `.mlmodelc`) or the
    /// energy VAD.
    static func makeVAD() async throws -> any VoiceActivityDetector {
        if let route = route(.vad), route.choice.engine == "silero_vad" {
            return try await SileroVAD(modelURL: url(route.choice))
        }
        return EnergyVAD()
    }

    /// Smart Turn when routed and installed (the setting still decides whether dictation uses it).
    static func makeTurnDetector() async throws -> (any TurnDetector)? {
        guard let route = route(.endOfTurn), route.choice.engine == "smart_turn" else { return nil }
        return try await SmartTurnDetector(modelURL: url(route.choice), computeUnit: computeUnit(route.choice))
    }
}

/// Installed = every file of the choice resolves in the models layout (development link or downloaded pack).
struct PackModelAvailability: ModelAvailability {
    func isInstalled(_ choice: ModelChoice) -> Bool { choice.files.allSatisfy { ModelLocator.resolve($0) != nil } }
}

/// Installed, except a language's large model while the user has ticked the small one and it is there.
struct DictationModelAvailability: ModelAvailability {
    func isInstalled(_ choice: ModelChoice) -> Bool {
        let installed = PackModelAvailability()
        let large: [String: Language] = ["gigaam_v3_e2e_rnnt": .ru, "parakeet_unified_en": .en]
        if let language = large[choice.engine], DictationLanguage.prefersCompact(language),
           let compact = Routing.table.cell(.dictation, RouteLanguage(language), .normal)?.choices.first(where: { $0.engine == "tinyasr" }),
           installed.isInstalled(compact) { return false }
        return installed.isInstalled(choice)
    }
}
