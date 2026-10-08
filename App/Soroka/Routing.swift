import Foundation
import Observation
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
    static let monitor = ConditionMonitor()

    /// Route for `task` under the current conditions.
    static func route(_ task: RouteTask, _ language: RouteLanguage = .auto) -> Route? {
        router.route(task: task, language: language, conditions: monitor.conditions)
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
            return try ParakeetEngine(modelURL: url(choice), quantization: choice.variant, encoderUnit: computeUnit(choice))
        default:
            throw SorokaError.modelNotFound(String(localized: "движок \(choice.engine)", comment: "Detail in «Soroka can't find a model (…)»"))
        }
    }

    /// GigaAM e2e_rnnt with the Swift decoder weights (`stepDirectory`), if linked.
    static func makeRNNT(_ choice: ModelChoice) throws -> GigaAMRNNTEngine {
        try GigaAMRNNTEngine(directory: directory(choice), encoderUnit: computeUnit(choice),
                             stepDirectory: choice.string("stepDirectory").map { ModelLocator.resolve($0) ?? ModelLocator.modelsDirectory.appending(path: $0) })
    }

    /// Silero (routed and installed for the active runtime: `.aimodel` on Core AI, `.mlmodelc` on Core ML) or the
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

/// Conditions and active routes for Settings → Диагностика (updated as the conditions change).
@MainActor @Observable
final class RoutingStatus {
    static let shared = RoutingStatus()

    private(set) var conditions: Set<RouteCondition> = []
    private(set) var machine = RuntimeConditions()

    private init() {
        Task { [weak self] in
            for await conditions in Routing.monitor.updates() {
                self?.conditions = conditions
                self?.machine = Routing.monitor.snapshot
            }
        }
    }

    var conditionsText: String {
        let active = RouteCondition.priority.filter(conditions.contains)
        return active.isEmpty ? RouteCondition.normal.title : active.map(\.title).joined(separator: ", ")
    }

    struct Row: Identifiable {
        let task: RouteTask
        let language: RouteLanguage
        let route: Route?
        var id: String { "\(task.rawValue)/\(language.rawValue)" }
    }

    var routes: [Row] {
        Routing.router.activeRoutes(conditions: conditions).map { Row(task: $0.task, language: $0.language, route: $0.route) }
    }
}
