import Foundation
import SorokaCore
import SorokaRouter

/// The first-run wait (`SetupStatus`, `SetupReading`) read from this app's downloads and dictation state.
@MainActor
final class SetupProgress {
    static let shared = SetupProgress()

    private var status = SetupStatus(visibleAfter: ModelPreparation.visibleAfter)

    /// What to show at `now`; nil when there is nothing to wait for (warm launches stay quiet).
    func reading(model: AppModel, delivery: ModelDelivery = .shared, preparation: ModelPreparation = .shared,
                 at now: Date) -> SetupReading? {
        status.reading(snapshot(model: model, delivery: delivery, preparation: preparation, at: now), at: now)
    }

    private func snapshot(model: AppModel, delivery: ModelDelivery, preparation: ModelPreparation,
                          at now: Date) -> SetupSnapshot {
        let steps = delivery.runSteps.map { step -> SetupSnapshot.Step in
            let state: SetupSnapshot.StepState = switch delivery.stages[step.id] {
            case .installed?: .installed
            case .extracting?: .extracting
            case .downloading?, .waiting?: .inFlight(receivedBytes: delivery.progress[step.id]?.receivedBytes ?? 0)
            case nil: .untouched(installed: delivery.isInstalled(step.id))
            }
            return SetupSnapshot.Step(bytes: step.bytes, state: state)
        }
        let activity: SetupSnapshot.DownloadActivity = switch delivery.activity {
        case .idle: .idle
        case .running: .running
        case .paused: .paused
        case .failed(let message): .failed(message)
        }
        let phase: SetupSnapshot.Phase = switch model.phase {
        case .starting: .starting
        case .needsSetup: .needsSetup
        case .failed(let message): .failed(message)
        case .ready, .listening, .processing: .other
        }
        var background: SetupReading.Background?
        if model.dictationWorks, let summary = preparation.summary(at: now) {
            let dictationFamily = model.dictationAsset.map { ModelFamily(file: $0.file) }
            let onlyDictation = preparation.rows(at: now).filter(\.isActive).allSatisfy { $0.family == dictationFamily }
            background = .init(remaining: summary.remaining, overdue: summary.overdue, onlyDictation: onlyDictation)
        }
        return SetupSnapshot(steps: steps, bytesPerSecond: delivery.measuredRate, activity: activity, phase: phase,
                             startingSince: model.startingSince, dictationWorks: model.dictationWorks,
                             hasDictationModel: model.hasDictationModel, setupMissing: model.setupMissing,
                             preparationEstimate: dictationEstimate(model: model, delivery: delivery),
                             background: background)
    }

    /// Seconds to dictation working once its recognizer loads: this Mac's measurement, else the seed. Before the
    /// recognizer is routed (its pack still downloading), the table's pick for the chosen languages.
    private func dictationEstimate(model: AppModel, delivery: ModelDelivery) -> Double {
        let estimates = PreparationEstimates()
        if let asset = model.dictationAsset { return estimates.readySeconds(file: asset.file, unit: asset.unit) }
        let selected = Set(delivery.selection.map(ModelDelivery.language(of:)))
        let language = Language.allCases.first { selected.contains($0.rawValue) } ?? .ru
        let compact = delivery.selection.contains(ModelDelivery.compactCode(language.rawValue))
        guard let choice = Routing.table.cell(.dictation, RouteLanguage(language), .normal)?.choices
                .first(where: { !compact || $0.engine == "tinyasr" }),
              let file = choice.files.first else {
            return ModelFamily.russian.seedReadySeconds(unit: "neuralEngine")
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
        if onlyDictation || !Features.calls {
            return overdue ? String(localized: "Диктовка ускорится чуть позже: подготовка идёт дольше обычного", comment: "Background preparation")
                : String(localized: "Диктовка ускорится через \(ApproxDuration.text(remaining))", comment: "Background preparation, e.g. «≈ 1 min»")
        }
        return overdue ? String(localized: "Модели для звонков и субтитров готовятся в фоне дольше обычного", comment: "Background preparation")
            : String(localized: "Модели для звонков и субтитров готовятся в фоне, осталось \(ApproxDuration.text(remaining))",
                     comment: "Background preparation, e.g. «≈ 3 min left»")
    }
}
