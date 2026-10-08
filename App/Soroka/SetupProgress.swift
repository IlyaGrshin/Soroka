import Foundation
import SorokaCore
import SorokaRouter

/// The first-run wait as the user sees it: one bar from «Скачать» to «Диктовка готова» (`SetupWait`: downloads, then
/// the dictation recognizer prepared for this Mac), then at most a quiet line for the models still preparing in the
/// background. Onboarding, the «Попробуйте» step and the menu all read it, so there is one ETA at a time.
struct SetupReading: Equatable {
    enum Stage: Equatable {
        case downloading(current: Int, count: Int)
        case unpacking(current: Int, count: Int)
        case paused(current: Int, count: Int)
        case downloadFailed(String)
        /// Dictation recognizer being prepared (or about to be, right after the download).
        case preparing
        /// Models are in place, but a permission from the earlier steps is missing, so dictation can't start.
        case waitingForSetup
        case dictationFailed(String)
        case ready
    }

    /// Models still preparing after dictation works (they never block it).
    struct Background: Equatable {
        var remaining: Double
        var overdue: Bool
        /// Only the dictation recognizer is left (it serves from the CPU until the Neural Engine takes over).
        var onlyDictation: Bool
    }

    var stage: Stage
    /// Drawn value: monotonic within one wait (`SetupMeter`).
    var fraction: Double
    var remaining: Double
    var overdue: Bool
    var background: Background?

    var isWaiting: Bool {
        switch stage {
        case .ready, .waitingForSetup: false
        default: true
        }
    }

    var failed: Bool {
        switch stage {
        case .downloadFailed, .dictationFailed: true
        default: false
        }
    }
}

@MainActor
final class SetupProgress {
    static let shared = SetupProgress()

    private var meter = SetupMeter()
    private var wasWaiting = false

    /// What to show at `now`; nil when there is nothing to wait for (warm launches stay quiet).
    func reading(model: AppModel, delivery: ModelDelivery = .shared, preparation: ModelPreparation = .shared,
                 at now: Date) -> SetupReading? {
        let steps = delivery.runSteps
        var done: Int64 = 0
        var finishedSteps = 0
        var unpacking = false
        for step in steps {
            switch delivery.stages[step.id] {
            case .installed?:
                done += step.bytes
                finishedSteps += 1
            case .extracting?:
                done += step.bytes
                unpacking = true
            case .downloading?, .waiting?:
                done += min(step.bytes, delivery.progress[step.id]?.receivedBytes ?? 0)
            case nil:
                if delivery.isInstalled(step.id) {
                    done += step.bytes
                    finishedSteps += 1
                }
            }
        }
        let total = steps.map(\.bytes).reduce(0, +)
        let starting = model.phase == .starting
        let elapsed = starting ? model.startingSince.map { now.timeIntervalSince($0) } : nil
        let wait = SetupWait(downloadTotalBytes: total, downloadDoneBytes: done, bytesPerSecond: delivery.measuredRate,
                             preparationEstimate: dictationEstimate(model: model, delivery: delivery),
                             preparationElapsed: elapsed, dictationReady: model.dictationWorks)

        let current = min(finishedSteps + 1, steps.count)
        let stage: SetupReading.Stage
        if wait.isDownloading {
            switch delivery.activity {
            case .failed(let message): stage = .downloadFailed(message)
            case .paused: stage = .paused(current: current, count: steps.count)
            case .idle, .running: stage = unpacking ? .unpacking(current: current, count: steps.count)
                : .downloading(current: current, count: steps.count)
            }
        } else if model.dictationWorks {
            stage = .ready
        } else if case .failed(let message) = model.phase {
            stage = .dictationFailed(message)
        } else if starting {
            // A warm start (cache hits) takes a fraction of a second: nothing to show for it.
            guard !steps.isEmpty || (elapsed ?? 0) >= ModelPreparation.visibleAfter else { return finish(nil) }
            stage = .preparing
        } else if model.phase == .needsSetup, model.hasDictationModel, model.setupMissing {
            guard !steps.isEmpty else { return finish(nil) }
            stage = .waitingForSetup
        } else if !steps.isEmpty, model.phase == .needsSetup {
            // Downloaded; the recognizer starts within a second (`refreshSetup`).
            stage = .preparing
        } else {
            stage = .ready
        }

        var background: SetupReading.Background?
        if model.dictationWorks, let summary = preparation.summary(at: now) {
            let dictationFamily = model.dictationAsset.map { ModelFamily(file: $0.file) }
            let onlyDictation = preparation.rows(at: now).filter(\.isActive).allSatisfy { $0.family == dictationFamily }
            background = .init(remaining: summary.remaining, overdue: summary.overdue, onlyDictation: onlyDictation)
        }
        if stage == .ready, steps.isEmpty, background == nil { return finish(nil) }

        let waiting = stage != .ready && stage != .waitingForSetup
        if waiting, !wasWaiting { meter.reset() } // a new wait, not the previous one continuing
        wasWaiting = waiting
        let fraction = waiting ? meter.show(wait) : 1
        return SetupReading(stage: stage, fraction: fraction, remaining: wait.remaining,
                            overdue: stage == .preparing && wait.overdue, background: background)
    }

    private func finish(_ reading: SetupReading?) -> SetupReading? {
        wasWaiting = false
        return reading
    }

    /// Seconds to dictation working once its recognizer loads: this Mac's measurement, else the seed. Before the
    /// recognizer is routed (its pack still downloading), the table's pick for the chosen languages.
    private func dictationEstimate(model: AppModel, delivery: ModelDelivery) -> Double {
        let estimates = PreparationEstimates()
        if let asset = model.dictationAsset { return estimates.readySeconds(file: asset.file, unit: asset.unit) }
        let language: RouteLanguage = delivery.selection.contains("ru") || delivery.selection.isEmpty ? .ru : .en
        guard let choice = Routing.table.cell(.dictation, language, .normal)?.choices.first,
              let file = choice.files.first else {
            return ModelFamily.russian.seedReadySeconds(unit: "neuralEngine", coreML: estimates.coreML)
        }
        return estimates.readySeconds(file: (file as NSString).lastPathComponent,
                                      unit: String(describing: Routing.computeUnit(choice)))
    }
}

extension SetupReading.Stage {
    /// One line under the bar.
    var text: String {
        switch self {
        case .downloading(let current, let count) where count > 1:
            String(localized: "Скачиваю модели · \(current) из \(count)", comment: "Setup stage: pack number of the total")
        case .downloading:
            String(localized: "Скачиваю модели…", comment: "Setup stage")
        case .unpacking(let current, let count) where count > 1:
            String(localized: "Проверяю и распаковываю · \(current) из \(count)", comment: "Setup stage: pack number of the total")
        case .unpacking:
            String(localized: "Проверяю и распаковываю…", comment: "Setup stage")
        case .paused(let current, let count) where count > 1:
            String(localized: "На паузе · \(current) из \(count)", comment: "Setup stage: downloads paused, pack number of the total")
        case .paused:
            String(localized: "На паузе", comment: "Setup stage: downloads paused")
        case .downloadFailed:
            String(localized: "Не удалось скачать модели", comment: "Setup stage")
        case .preparing:
            String(localized: "Готовлю распознавание для этого Mac…", comment: "Setup stage")
        case .waitingForSetup:
            String(localized: "Модели установлены. Диктовке нужны разрешения из предыдущих шагов.", comment: "Setup stage")
        case .dictationFailed:
            String(localized: "Диктовка не запустилась", comment: "Setup stage")
        case .ready:
            String(localized: "Диктовка готова", comment: "Setup stage")
        }
    }
}

extension SetupReading.Background {
    /// «Модели для звонков и субтитров готовятся в фоне, осталось ≈ 3 мин».
    var text: String {
        if onlyDictation {
            return overdue ? String(localized: "Диктовка ускорится чуть позже: подготовка идёт дольше обычного", comment: "Background preparation")
                : String(localized: "Диктовка ускорится через \(ApproxDuration.text(remaining))", comment: "Background preparation, e.g. «≈ 1 min»")
        }
        return overdue ? String(localized: "Модели для звонков и субтитров готовятся в фоне дольше обычного", comment: "Background preparation")
            : String(localized: "Модели для звонков и субтитров готовятся в фоне, осталось \(ApproxDuration.text(remaining))",
                     comment: "Background preparation, e.g. «≈ 3 min left»")
    }
}
