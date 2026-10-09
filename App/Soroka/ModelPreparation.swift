import Foundation
import Observation
import SorokaInference

/// Model preparation for this Mac, as the user sees it: Core AI specialization and the Neural Engine compiler on the
/// first launch, after a pack install or an OS update (≈ 1–2 min per model, sometimes longer; warm loads take ms).
/// Fed by `ModelLoadEvents` (CoreAIRunner). Loads finishing within `visibleAfter` never show, so warm launches stay quiet.
/// Times are computed for a given `now`: views tick with `TimelineView` (≤ 1 Hz), the model changes only on events.
@MainActor @Observable
final class ModelPreparation {
    static let shared = ModelPreparation()

    enum State: Equatable {
        /// Queued behind other models (prewarm runs one at a time).
        case waiting
        case preparing(since: Date)
        /// Serving from the CPU while the Neural Engine model is prepared (dictation already works).
        case bridged(since: Date)
        case ready(seconds: Double)
        case failed(String)
    }

    struct Row: Identifiable, Equatable {
        /// `file|unit`.
        let id: String
        let file: String
        let unit: String
        var state: State
        /// Expected cold preparation time, seconds (measured on this Mac / OS build if known, else the seed table).
        var estimate: Double
        var family: ModelFamily { ModelFamily(file: file) }

        var isActive: Bool {
            switch state {
            case .waiting, .preparing, .bridged: true
            case .ready, .failed: false
            }
        }

        func elapsed(at now: Date) -> Double? {
            switch state {
            case .preparing(let since), .bridged(let since): max(0, now.timeIntervalSince(since))
            default: nil
            }
        }

        /// Seconds left by the estimate; nil when finished; 0 when overdue (see `isOverdue`).
        func remaining(at now: Date) -> Double? {
            switch state {
            case .waiting: estimate
            case .preparing, .bridged: max(0, estimate - (elapsed(at: now) ?? 0))
            case .ready, .failed: nil
            }
        }

        func isOverdue(at now: Date) -> Bool { (elapsed(at: now) ?? 0) > estimate }

        /// Share of the estimate done (capped below 1 while running).
        func done(at now: Date) -> Double {
            switch state {
            case .waiting: 0
            case .preparing, .bridged: min(0.95, (elapsed(at: now) ?? 0) / max(estimate, 0.1))
            case .ready, .failed: 1
            }
        }
    }

    private struct Active {
        let load: ModelLoad
        var kind: ModelLoadEvent.Kind
        var startedAt: Date?
    }

    /// Unfinished loads by id.
    private var active: [UInt64: Active] = [:]
    /// Finished rows of the current batch (keyed by `file|unit`).
    private var finished: [String: Row] = [:]
    private var lastFinish = Date.distantPast
    /// Clock of the views: ticks once a second while a load is unfinished (calm updates, nothing runs when idle).
    private(set) var now = Date()
    @ObservationIgnored private var ticker: Task<Void, Never>?
    @ObservationIgnored private var listener: Task<Void, Never>?
    @ObservationIgnored private let estimates: PreparationEstimates

    /// A load still running after this many seconds is shown (warm cache loads take milliseconds).
    static let visibleAfter = 1.0

    init(listen: Bool = true, estimates: PreparationEstimates = PreparationEstimates()) {
        self.estimates = estimates
        guard listen else { return }
        listener = Task { [weak self] in
            for await event in ModelLoadEvents.stream() {
                self?.apply(event)
            }
        }
    }

    func apply(_ event: ModelLoadEvent) {
        let load = event.load
        if !event.isFinal, active.isEmpty, event.date.timeIntervalSince(lastFinish) > 60 { finished = [:] }
        switch event.kind {
        case .queued:
            active[load.id] = Active(load: load, kind: .queued, startedAt: nil)
        case .started, .cpuBridged:
            let started = active[load.id]?.startedAt ?? event.date
            active[load.id] = Active(load: load, kind: event.kind, startedAt: started)
        case .ready(let source, let milliseconds):
            active[load.id] = nil
            let seconds = milliseconds / 1000
            if source == .jit || source == .aot { estimates.record(file: load.file, unit: load.unit, seconds: seconds) }
            if seconds >= Self.visibleAfter || finished[Self.key(load)] != nil {
                finished[Self.key(load)] = Row(id: Self.key(load), file: load.file, unit: load.unit,
                                               state: .ready(seconds: seconds), estimate: estimate(load))
            }
            lastFinish = event.date
        case .failed(let message):
            active[load.id] = nil
            finished[Self.key(load)] = Row(id: Self.key(load), file: load.file, unit: load.unit, state: .failed(message),
                                           estimate: estimate(load))
            lastFinish = event.date
        }
        if active.isEmpty {
            ticker?.cancel()
            ticker = nil
            now = .now
        } else if ticker == nil {
            ticker = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(1))
                    self?.now = .now
                }
            }
        }
    }

    /// Rows / summary / state at the views' clock (`now`).
    var rows: [Row] { rows(at: now) }
    var summary: Summary? { summary(at: now) }

    private static func key(_ load: ModelLoad) -> String { load.file + "|" + load.unit }

    private func estimate(_ load: ModelLoad) -> Double { estimates.seconds(file: load.file, unit: load.unit) }

    /// Rows worth showing at `now`: loads running ≥ `visibleAfter` (and those queued behind them), finished ones of
    /// the batch that took that long, failures. Ordered by model family.
    func rows(at now: Date) -> [Row] {
        var byKey = finished
        var running: [String: [Active]] = [:]
        for item in active.values { running[Self.key(item.load), default: []].append(item) }
        let anyVisible = active.values.contains { ($0.startedAt.map { now.timeIntervalSince($0) } ?? 0) >= Self.visibleAfter }
        for (key, items) in running {
            let started = items.compactMap(\.startedAt)
            let since = started.min()
            let state: State
            if let since {
                // Bridged only when every started load of this asset already serves from the CPU.
                let bridged = items.filter { $0.startedAt != nil }.allSatisfy { $0.kind == .cpuBridged }
                guard now.timeIntervalSince(since) >= Self.visibleAfter || byKey[key] != nil || bridged else { continue }
                state = bridged ? .bridged(since: since) : .preparing(since: since)
            } else {
                guard anyVisible else { continue }
                state = .waiting
            }
            byKey[key] = Row(id: key, file: items[0].load.file, unit: items[0].load.unit, state: state,
                             estimate: estimate(items[0].load))
        }
        return byKey.values.sorted { ($0.family.order, $0.id) < ($1.family.order, $1.id) }
    }

    /// Summary of the visible rows at `now`.
    struct Summary: Equatable {
        /// Weighted by the estimates (a slow model counts more).
        var fraction: Double
        /// Seconds left by the estimates (sum: the Neural Engine compiler works on one model at a time).
        var remaining: Double
        /// Every running model has passed its estimate.
        var overdue: Bool
        var readyCount: Int
        var total: Int
        /// Some model is still bridged on the CPU and none is preparing from scratch.
        var bridgedOnly: Bool
    }

    func summary(at now: Date) -> Summary? {
        let rows = rows(at: now)
        guard rows.contains(where: \.isActive) else { return nil }
        let weight = rows.reduce(0) { $0 + $1.estimate }
        let done = rows.reduce(0) { $0 + $1.done(at: now) * $1.estimate }
        let running = rows.filter(\.isActive)
        let remaining = running.reduce(0) { $0 + ($1.remaining(at: now) ?? 0) }
        let started = running.filter { $0.elapsed(at: now) != nil }
        return Summary(fraction: weight > 0 ? done / weight : 0, remaining: remaining,
                       overdue: remaining < 1 && !started.isEmpty && started.allSatisfy { $0.isOverdue(at: now) },
                       readyCount: rows.count - running.count, total: rows.count,
                       bridgedOnly: running.allSatisfy { if case .bridged = $0.state { true } else { false } })
    }
}

/// What a model asset is, for the user (and its seed estimate).
enum ModelFamily: Equatable {
    case russian, english, speakers, endOfTurn, voiceActivity, other

    init(file: String) {
        let f = file.lowercased()
        self = f.contains("gigaam") ? .russian : f.contains("parakeet") ? .english : f.contains("nemotron") ? .speakers
            : f.contains("smart_turn") ? .endOfTurn : f.contains("silero") ? .voiceActivity : .other
    }

    var title: String {
        switch self {
        case .russian: String(localized: "Русский · GigaAM", comment: "Model being prepared: purpose · model name")
        case .english: String(localized: "Английский · Parakeet", comment: "Model being prepared: purpose · model name")
        case .speakers: String(localized: "Собеседники · Nemotron", comment: "Model being prepared: purpose · model name")
        case .endOfTurn: String(localized: "Конец фразы · Smart Turn", comment: "Model being prepared: purpose · model name")
        case .voiceActivity: String(localized: "Паузы в речи · Silero", comment: "Model being prepared: purpose · model name")
        case .other: String(localized: "Модель", comment: "Model being prepared, unknown kind")
        }
    }

    var symbol: String {
        switch self {
        case .russian, .english: "character.bubble"
        case .speakers: "person.2.wave.2"
        case .endOfTurn: "text.bubble"
        case .voiceActivity: "waveform"
        case .other: "cpu"
        }
    }

    var order: Int {
        switch self {
        case .russian: 0
        case .english: 1
        case .speakers: 2
        case .endOfTurn: 3
        case .voiceActivity: 4
        case .other: 5
        }
    }

    /// Cold preparation time, Neural Engine. Core AI: the first launch of a release build (M4, macOS 27.0, 2026-10-06):
    /// GigaAM 69 s, Parakeet EN 75 s, Nemotron 35 s, Smart Turn 61 s (the compiler service was cold; warm ~2 s).
    /// Core ML (the runtime on every OS; M4 on macOS 27.0, 2026-10-09, plan.md «Core ML везде»): with the default
    /// specialization on the ANE (`CoreMLSpecialization.policy`) GigaAM 58 s (5 buckets), Parakeet EN 70 s
    /// (4 functions), Nemotron 11 s, Smart Turn 0.5 s; Silero is CPU only. Approximate, shown with «≈»; replaced by this
    /// Mac's own measurement after the first preparation.
    func seedSeconds(unit: String, coreML: Bool = false) -> Double {
        let ane = unit == "neuralEngine" || unit == "default"
        if coreML {
            switch self {
            case .russian: return ane ? 58 : 2
            case .english: return ane ? 70 : 3
            case .speakers: return ane ? 11 : 1
            case .endOfTurn: return ane ? 1 : 1
            case .voiceActivity: return 1
            case .other: return ane ? 60 : 5
            }
        }
        switch self {
        case .russian: return ane ? 70 : 5
        case .english: return ane ? 75 : unit == "gpu" ? 25 : 10
        case .speakers: return ane ? 35 : 5
        case .endOfTurn: return ane ? 60 : 2
        case .voiceActivity: return 1
        case .other: return ane ? 60 : 10
        }
    }

    /// Seconds from loading this dictation recognizer to dictation working. On the Neural Engine the recognizers
    /// serve from the CPU: Core AI after `cpuBridgeAfter` (2 s) plus a cold CPU specialization (GigaAM 4.2 s), Core ML
    /// right away when its ANE programs are not cached yet (`ANECompileLog`: first answer after 1.6 s for GigaAM,
    /// 3.5 s for Parakeet), plus VAD and the microphone; elsewhere they wait for the whole preparation.
    func seedReadySeconds(unit: String, coreML: Bool = false) -> Double {
        let ane = unit == "neuralEngine" || unit == "default"
        switch self {
        case .russian: return ane ? (coreML ? 4 : 8) : seedSeconds(unit: unit, coreML: coreML) + 1
        case .english: return ane ? (coreML ? 6 : 14) : seedSeconds(unit: unit, coreML: coreML) + 1
        default: return seedSeconds(unit: unit, coreML: coreML)
        }
    }
}

/// Cold preparation times: measured ones per (asset, compute unit, OS build, chip) in UserDefaults, else the seeds.
/// An OS update changes the build, so its first preparation falls back to the seeds and is then measured again.
struct PreparationEstimates: @unchecked Sendable {
    static let defaultsKey = "modelPreparationSeconds"
    var defaults: UserDefaults = .standard
    var osBuild: String = Self.currentOSBuild
    var architecture: String = ModelRuntime.deviceArchitectureName ?? "none"
    /// Core ML: seeds of the Core ML runtime, and a Core AI asset name (`<name>.aimodel`, from routing) counts as its
    /// `.mlmodelc` sibling, the name its load events carry.
    var coreML: Bool = ModelRuntime.active == .coreML

    private func key(file: String, unit: String) -> String {
        let file = coreML && file.hasSuffix(".aimodel") ? String(file.dropLast("aimodel".count)) + "mlmodelc" : file
        return [file, unit, osBuild, architecture].joined(separator: "|")
    }

    func seconds(file: String, unit: String) -> Double {
        let measured = (defaults.dictionary(forKey: Self.defaultsKey) as? [String: Double])?[key(file: file, unit: unit)]
        return measured ?? ModelFamily(file: file).seedSeconds(unit: unit, coreML: coreML)
    }

    /// A fresh preparation (not a cache hit) took `seconds`; averaged with the previous measurement.
    func record(file: String, unit: String, seconds: Double) {
        // On Core ML a Core AI load is the migration fallback (`ModelRuntime.coreAIFallback`): not this runtime's time.
        guard seconds >= 0.5, !(coreML && file.hasSuffix(".aimodel")) else { return }
        store(key(file: file, unit: unit), seconds)
    }

    /// Time from loading the dictation recognizer `file` to dictation working (`seedReadySeconds` until measured).
    func readySeconds(file: String, unit: String) -> Double {
        let measured = (defaults.dictionary(forKey: Self.defaultsKey) as? [String: Double])?[key(file: file, unit: "ready:" + unit)]
        return measured ?? ModelFamily(file: file).seedReadySeconds(unit: unit, coreML: coreML)
    }

    /// A cold start of dictation took `seconds` (warm starts, under `readyMinimum`, say nothing about the next cold one).
    func recordReady(file: String, unit: String, seconds: Double) {
        guard seconds >= Self.readyMinimum else { return }
        store(key(file: file, unit: "ready:" + unit), seconds)
    }

    /// Below this a dictation start was warm (cache hits take well under a second; the CPU bridge waits 2 s first).
    static let readyMinimum = 1.5

    private func store(_ key: String, _ seconds: Double) {
        var table = defaults.dictionary(forKey: Self.defaultsKey) as? [String: Double] ?? [:]
        table[key] = table[key].map { ($0 + seconds) / 2 } ?? seconds
        defaults.set(table, forKey: Self.defaultsKey)
    }

    static var currentOSBuild: String {
        var size = 0
        sysctlbyname("kern.osversion", nil, &size, nil, 0)
        var buffer = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("kern.osversion", &buffer, &size, nil, 0)
        return String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}

/// «≈ 40 с» / «≈ 1 мин 20 с»: rounded up to calm steps so the text changes rarely.
enum ApproxDuration {
    static func text(_ seconds: Double) -> String {
        let step: Double = seconds > 120 ? 30 : seconds > 60 ? 10 : seconds > 10 ? 5 : 1
        let rounded = max(1, (seconds / step).rounded(.up) * step)
        return "≈\u{00A0}" + Duration.seconds(rounded).formatted(.units(allowed: [.days, .hours, .minutes, .seconds], width: .abbreviated,
                                                                 maximumUnitCount: 2)).nonBreaking
    }

    /// «0:23» / «1:05:10».
    static func elapsed(_ seconds: Double) -> String {
        Duration.seconds(Int(seconds)).formatted(.time(pattern: seconds >= 3600 ? .hourMinuteSecond : .minuteSecond))
    }

    /// «1 мин 12 с».
    static func spent(_ seconds: Double) -> String {
        let text = seconds < 1 ? "<\u{00A0}" + Duration.seconds(1).formatted(.units(allowed: [.seconds], width: .abbreviated)) : Duration.seconds(seconds.rounded()).formatted(
            .units(allowed: [.hours, .minutes, .seconds], width: .abbreviated, maximumUnitCount: 2))
        return text.nonBreaking
    }
}

extension String {
    /// Spaces → no-break spaces: a duration («1 мин 40 с») never splits across lines.
    var nonBreaking: String { replacingOccurrences(of: " ", with: "\u{00A0}") }
}
