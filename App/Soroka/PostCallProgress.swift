import Foundation
import SorokaCalls
import SorokaCore
import SorokaMetrics
import Synchronization

/// Post-call processing as the user sees it («Обрабатываю звонок…»): stage, fraction and time left.
/// ETA: a prior from the measured speed (≈ 41 s per hour of audio on M4, refined by this Mac's past calls), blended
/// with the live throughput of the recognition pass once it has made some progress.
struct PostCallStatus: Equatable {
    enum Stage: Equatable {
        /// Live transcription of the last seconds and captions are finishing.
        case finishing
        /// Speaker turns of the app channel (Nemotron offline; includes loading the model).
        case diarizing
        case identifying(done: Int, total: Int)
        case recognizing(Language?, done: Int, total: Int)
        case saving

        var title: String {
            switch self {
            case .finishing: String(localized: "Завершаю запись…", comment: "Post-call stage")
            case .diarizing: String(localized: "Разделяю собеседников…", comment: "Post-call stage")
            case let .identifying(done, total): String(localized: "Определяю язык реплик · \(done) из \(total)", comment: "Post-call stage")
            case let .recognizing(language?, done, total):
                String(localized: "Распознаю реплики (\(language.rawValue.uppercased())) · \(done) из \(total)", comment: "Post-call stage; the first argument is a language code, RU or EN")
            case let .recognizing(nil, done, total): String(localized: "Распознаю реплики · \(done) из \(total)", comment: "Post-call stage")
            case .saving: String(localized: "Сохраняю расшифровку…", comment: "Post-call stage")
            }
        }
    }

    var stage: Stage
    /// Audio of the app channel, seconds.
    var audioSeconds: Double
    var startedAt: Date
    /// Share of the whole post-call work, nil while unknown (finishing).
    var fraction: Double?
    /// Fraction of the turns pass (language ID + recognition) and when it started — the live throughput.
    var passFraction = 0.0
    var passStartedAt: Date?
    /// Expected total of the diarization + turns pass, seconds (prior).
    var expectedTotal: Double

    /// Share of the expected time spent in diarization (Nemotron offline ≈ 5 s per hour vs ≈ 41 s in all).
    static let diarizationShare = 0.15

    /// Seconds left at `now`; nil when it can't be told (finishing, saving).
    func remaining(at now: Date) -> Double? {
        switch stage {
        case .finishing, .saving: return nil
        case .diarizing:
            return max(expectedTotal * (1 - Self.diarizationShare), expectedTotal - now.timeIntervalSince(startedAt))
        case .identifying, .recognizing:
            let prior = expectedTotal * (1 - Self.diarizationShare) * (1 - passFraction)
            guard let passStartedAt, passFraction > 0.02 else { return prior }
            let elapsed = now.timeIntervalSince(passStartedAt)
            let live = elapsed * (1 - passFraction) / passFraction
            let trust = min(1, passFraction / 0.2) // live speed takes over by 20 % of the pass
            return trust * live + (1 - trust) * prior
        }
    }

    /// The overall bar: diarization is the first `diarizationShare`, the turns pass the rest.
    static func overall(_ stage: Stage, passFraction: Double) -> Double? {
        switch stage {
        case .finishing: nil
        case .diarizing: 0
        case .identifying, .recognizing: diarizationShare + (1 - diarizationShare) * passFraction
        case .saving: 1
        }
    }
}

/// Post-call speed of this Mac: seconds of processing per hour of audio (UserDefaults; seeded with the M4 measurement).
enum PostCallSpeed {
    static let defaultsKey = "postCallSecondsPerAudioHour"
    static let seed = 41.0

    static var secondsPerHour: Double {
        let stored = UserDefaults.standard.double(forKey: defaultsKey)
        return stored > 0 ? stored : seed
    }

    /// Expected diarization + recognition time for `audioSeconds`, with ~2 s for loading the models.
    static func expected(audioSeconds: Double) -> Double { 2 + audioSeconds / 3600 * secondsPerHour }

    /// Records a finished pass (calls ≥ 2 min only: short ones are dominated by fixed costs).
    static func record(audioSeconds: Double, seconds: Double) {
        guard audioSeconds >= 120, seconds > 0 else { return }
        let measured = seconds / audioSeconds * 3600
        PerfRecorder.shared.record("calls.post_s_per_audio_h", measured)
        let old = UserDefaults.standard.double(forKey: defaultsKey)
        UserDefaults.standard.set(old > 0 ? (old + measured) / 2 : measured, forKey: defaultsKey)
    }
}

/// Latest `CallFinalPass.Progress` from the recognition task; the main actor samples it (≤ 4 Hz).
final class PostCallProgressBox: Sendable {
    private let latest = Mutex<CallFinalPass.Progress?>(nil)
    func set(_ progress: CallFinalPass.Progress) { latest.withLock { $0 = progress } }
    var value: CallFinalPass.Progress? { latest.withLock { $0 } }
}
