/// First-run setup as one wait, from «Скачать» to «Диктовка готова»: the model downloads, then the dictation
/// recognizer prepared for this Mac. Both stages are measured in estimated seconds, so the bar moves at the pace of
/// the clock and the time left is their sum from the first second (a seed throughput until one is measured).
/// Models that only calls and captions need are not part of it: they prepare in the background afterwards.
public struct SetupWait: Sendable, Equatable {
    /// Assumed throughput before the first measurement (typical broadband, ~20 MB/s): the ETA is known at once.
    public static let seedBytesPerSecond: Double = 20_000_000
    /// A running stage never shows more than this share of itself done before it finishes.
    public static let runningCap = 0.95

    /// Bytes this run downloads (0 = nothing to download).
    public var downloadTotalBytes: Int64
    public var downloadDoneBytes: Int64
    /// Measured transfer rate; nil before the first measurement.
    public var bytesPerSecond: Double?
    /// Seconds from the start of preparation to dictation working (measured on this Mac / OS, else seeded).
    public var preparationEstimate: Double
    /// Seconds since preparation started; nil = not started yet.
    public var preparationElapsed: Double?
    /// Dictation works (possibly on the CPU while the Neural Engine model is still prepared).
    public var dictationReady: Bool

    public init(downloadTotalBytes: Int64 = 0, downloadDoneBytes: Int64 = 0, bytesPerSecond: Double? = nil,
                preparationEstimate: Double, preparationElapsed: Double? = nil, dictationReady: Bool = false) {
        self.downloadTotalBytes = max(0, downloadTotalBytes)
        self.downloadDoneBytes = min(max(0, downloadDoneBytes), max(0, downloadTotalBytes))
        self.bytesPerSecond = bytesPerSecond
        self.preparationEstimate = max(0, preparationEstimate)
        self.preparationElapsed = preparationElapsed.map { max(0, $0) }
        self.dictationReady = dictationReady
    }

    /// The rate the estimate uses (measured, else the seed).
    public var rate: Double { bytesPerSecond.flatMap { $0 > 1 ? $0 : nil } ?? Self.seedBytesPerSecond }

    public var isDownloading: Bool { downloadDoneBytes < downloadTotalBytes }
    public var isFinished: Bool { !isDownloading && dictationReady }

    /// Stage weights in estimated seconds.
    public var downloadSeconds: Double { Double(downloadTotalBytes) / rate }
    public var preparationSeconds: Double { preparationEstimate }

    public var downloadRemaining: Double { Double(downloadTotalBytes - downloadDoneBytes) / rate }

    public var preparationRemaining: Double {
        if dictationReady { return 0 }
        return max(0, preparationEstimate - (preparationElapsed ?? 0))
    }

    /// Seconds left: remaining download + remaining preparation (one total ETA).
    public var remaining: Double { downloadRemaining + preparationRemaining }

    /// Preparation has run past its estimate (the time left reads «дольше обычного»).
    public var overdue: Bool {
        guard !isDownloading, !dictationReady, let elapsed = preparationElapsed else { return false }
        return elapsed > preparationEstimate
    }

    /// Share done, weighted by the stages' estimated seconds. A stage still running stays below `runningCap`.
    public var fraction: Double {
        if isFinished { return 1 }
        let download = downloadSeconds
        let preparation = preparationSeconds
        let total = download + preparation
        guard total > 0 else { return 0 }
        let downloaded = isDownloading ? min(download - downloadRemaining, download * Self.runningCap) : download
        let prepared: Double = if dictationReady {
            preparation
        } else {
            min(preparationElapsed ?? 0, preparation * Self.runningCap)
        }
        return min(1, max(0, (downloaded + prepared) / total))
    }
}

/// The bar of a `SetupWait` as shown: never moves backwards (a faster measured rate shrinks the download's weight,
/// an engine restart resets the preparation clock), never restarts within one setup.
public struct SetupMeter: Sendable, Equatable {
    public private(set) var shown: Double = 0

    public init() {}

    /// The value to draw for `wait`.
    public mutating func show(_ wait: SetupWait) -> Double {
        shown = max(shown, wait.fraction)
        return shown
    }

    /// A new setup (another download after the previous one finished).
    public mutating func reset() { shown = 0 }
}
