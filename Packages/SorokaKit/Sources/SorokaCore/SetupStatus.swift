import Foundation

/// The first-run wait as the user sees it: one bar from «Скачать» to «Диктовка готова» (`SetupWait`: downloads, then
/// the dictation recognizer prepared for this Mac), then at most a quiet line for the models still preparing in the
/// background. Onboarding, the «Попробуйте» step and the menu all read it, so there is one ETA at a time.
public struct SetupReading: Sendable, Equatable {
    public enum Stage: Sendable, Equatable {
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
    public struct Background: Sendable, Equatable {
        public var remaining: Double
        public var overdue: Bool
        /// Only the dictation recognizer is left (it serves from the CPU until the Neural Engine takes over).
        public var onlyDictation: Bool

        public init(remaining: Double, overdue: Bool, onlyDictation: Bool) {
            self.remaining = remaining
            self.overdue = overdue
            self.onlyDictation = onlyDictation
        }
    }

    public var stage: Stage
    /// Drawn value: monotonic within one wait (`SetupMeter`).
    public var fraction: Double
    public var remaining: Double
    public var overdue: Bool
    public var background: Background?

    public init(stage: Stage, fraction: Double, remaining: Double, overdue: Bool, background: Background? = nil) {
        self.stage = stage
        self.fraction = fraction
        self.remaining = remaining
        self.overdue = overdue
        self.background = background
    }

    public var isWaiting: Bool {
        switch stage {
        case .ready, .waitingForSetup: false
        default: true
        }
    }

    public var failed: Bool {
        switch stage {
        case .downloadFailed, .dictationFailed: true
        default: false
        }
    }
}

/// Everything the setup status reads at one moment: the model downloads of this run and the dictation's state
/// (the app builds it from `ModelDelivery` and `AppModel`).
public struct SetupSnapshot: Sendable {
    public enum StepState: Sendable, Equatable {
        case installed
        /// Downloaded, being checked and unpacked.
        case extracting
        /// Waiting or downloading: `receivedBytes` so far.
        case inFlight(receivedBytes: Int64)
        /// Not touched by this run; `installed`: already on disk.
        case untouched(installed: Bool)
    }

    public struct Step: Sendable, Equatable {
        public var bytes: Int64
        public var state: StepState

        public init(bytes: Int64, state: StepState) {
            self.bytes = bytes
            self.state = state
        }
    }

    public enum DownloadActivity: Sendable, Equatable {
        case idle, running, paused
        case failed(String)
    }

    public enum Phase: Sendable, Equatable {
        /// The recognizer is loading.
        case starting
        /// A permission or the dictation model is missing.
        case needsSetup
        case failed(String)
        /// Ready, recording or inserting.
        case other
    }

    public var steps: [Step]
    public var bytesPerSecond: Double?
    public var activity: DownloadActivity
    public var phase: Phase
    /// When the recognizer started loading.
    public var startingSince: Date?
    public var dictationWorks: Bool
    public var hasDictationModel: Bool
    public var setupMissing: Bool
    /// Seconds to dictation working once its recognizer loads.
    public var preparationEstimate: Double
    /// Models still preparing in the background (asked only while dictation works).
    public var background: SetupReading.Background?

    public init(steps: [Step] = [], bytesPerSecond: Double? = nil, activity: DownloadActivity = .idle, phase: Phase = .other,
                startingSince: Date? = nil, dictationWorks: Bool = false, hasDictationModel: Bool = true,
                setupMissing: Bool = false, preparationEstimate: Double = 0, background: SetupReading.Background? = nil) {
        self.steps = steps
        self.bytesPerSecond = bytesPerSecond
        self.activity = activity
        self.phase = phase
        self.startingSince = startingSince
        self.dictationWorks = dictationWorks
        self.hasDictationModel = hasDictationModel
        self.setupMissing = setupMissing
        self.preparationEstimate = preparationEstimate
        self.background = background
    }
}

/// Turns snapshots into what the user sees (`SetupReading`), keeping the bar monotonic within one wait.
public struct SetupStatus: Sendable {
    /// A recognizer start shorter than this (a warm cache) shows nothing (s).
    public let visibleAfter: Double
    private var meter = SetupMeter()
    private var wasWaiting = false

    public init(visibleAfter: Double) { self.visibleAfter = visibleAfter }

    /// What to show at `now`; nil when there is nothing to wait for (warm launches stay quiet).
    public mutating func reading(_ snapshot: SetupSnapshot, at now: Date) -> SetupReading? {
        let steps = snapshot.steps
        var done: Int64 = 0
        var finishedSteps = 0
        var unpacking = false
        for step in steps {
            switch step.state {
            case .installed:
                done += step.bytes
                finishedSteps += 1
            case .extracting:
                done += step.bytes
                unpacking = true
            case .inFlight(let received):
                done += min(step.bytes, received)
            case .untouched(let installed):
                if installed {
                    done += step.bytes
                    finishedSteps += 1
                }
            }
        }
        let total = steps.map(\.bytes).reduce(0, +)
        let starting = snapshot.phase == .starting
        let elapsed = starting ? snapshot.startingSince.map { now.timeIntervalSince($0) } : nil
        let wait = SetupWait(downloadTotalBytes: total, downloadDoneBytes: done, bytesPerSecond: snapshot.bytesPerSecond,
                             preparationEstimate: snapshot.preparationEstimate, preparationElapsed: elapsed,
                             dictationReady: snapshot.dictationWorks)

        let current = min(finishedSteps + 1, steps.count)
        let stage: SetupReading.Stage
        if wait.isDownloading {
            switch snapshot.activity {
            case .failed(let message): stage = .downloadFailed(message)
            case .paused: stage = .paused(current: current, count: steps.count)
            case .idle, .running: stage = unpacking ? .unpacking(current: current, count: steps.count)
                : .downloading(current: current, count: steps.count)
            }
        } else if snapshot.dictationWorks {
            stage = .ready
        } else if case .failed(let message) = snapshot.phase {
            stage = .dictationFailed(message)
        } else if starting {
            // A warm start (cache hits) takes a fraction of a second: nothing to show for it.
            guard !steps.isEmpty || (elapsed ?? 0) >= visibleAfter else { return finish(nil) }
            stage = .preparing
        } else if snapshot.phase == .needsSetup, snapshot.hasDictationModel, snapshot.setupMissing {
            guard !steps.isEmpty else { return finish(nil) }
            stage = .waitingForSetup
        } else if !steps.isEmpty, snapshot.phase == .needsSetup {
            // Downloaded; the recognizer starts within a second.
            stage = .preparing
        } else {
            stage = .ready
        }

        let background = snapshot.dictationWorks ? snapshot.background : nil
        if stage == .ready, steps.isEmpty, background == nil { return finish(nil) }

        let waiting = stage != .ready && stage != .waitingForSetup
        if waiting, !wasWaiting { meter.reset() } // a new wait, not the previous one continuing
        wasWaiting = waiting
        let fraction = waiting ? meter.show(wait) : 1
        return SetupReading(stage: stage, fraction: fraction, remaining: wait.remaining,
                            overdue: stage == .preparing && wait.overdue, background: background)
    }

    private mutating func finish(_ reading: SetupReading?) -> SetupReading? {
        wasWaiting = false
        return reading
    }
}
