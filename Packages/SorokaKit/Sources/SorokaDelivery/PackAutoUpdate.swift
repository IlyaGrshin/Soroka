import Foundation

/// Background updates of installed model packs (the app's `ModelDelivery`): when to fetch the signed manifest, which
/// packs to update, and whether to download, pause or swap files now. Pure decisions, no I/O, so they are tested
/// without a host.
///
/// - Only packs already installed by the downloader are updated (a new version for this app version and runtime, or
///   this Mac's add-on); nothing is installed or removed in the background.
/// - A pack whose newer version needs a newer app is `blocked`: nothing is downloaded (Sparkle updates the app).
/// - Downloads start only between sessions, outside Low Power Mode, with room on disk and on a network that is
///   neither expensive nor constrained (URLSession refuses those for the background downloader; see
///   `ModelDownloader.Configuration.allowsExpensiveNetwork`).
public enum PackAutoUpdate {
    public enum Trigger: String, Sendable {
        /// Shortly after launch (`Schedule.launchDelay`).
        case launch
        /// The periodic timer while running.
        case timer
        /// The Mac woke from sleep.
        case wake
        /// Developer tools: check now.
        case manual
    }

    public struct Schedule: Sendable, Hashable {
        /// Between manifest checks while running.
        public var interval: TimeInterval
        /// After launch, so the check does not compete with the first model preparation.
        public var launchDelay: TimeInterval
        /// A launch checks only when the last check is at least this old (frequent relaunches stay quiet).
        public var launchGap: TimeInterval
        /// How often the timer looks again: a due check, or a deferred download whose conditions may have cleared.
        public var tick: TimeInterval

        public init(interval: TimeInterval = 86_400, launchDelay: TimeInterval = 120, launchGap: TimeInterval = 3_600,
                    tick: TimeInterval = 1_800) {
            self.interval = interval
            self.launchDelay = launchDelay
            self.launchGap = launchGap
            self.tick = tick
        }

        /// A schedule for testing (`interval` seconds between checks): every delay shrinks with it.
        public static func testing(interval: TimeInterval) -> Self {
            let interval = max(10, interval)
            return Self(interval: interval, launchDelay: min(120, interval / 2), launchGap: min(3_600, interval),
                        tick: min(1_800, max(5, interval / 4)))
        }

        /// The manifest should be fetched now. A last check in the future (the clock moved back) counts as due.
        public func isDue(_ trigger: Trigger, lastCheck: Date?, now: Date) -> Bool {
            guard let lastCheck, lastCheck <= now else { return true }
            let age = now.timeIntervalSince(lastCheck)
            switch trigger {
            case .manual: return true
            case .launch: return age >= min(launchGap, interval)
            case .timer, .wake: return age >= interval
            }
        }
    }

    /// The Mac and the app right now (read by the app; `restrictedNetwork` comes from the last refused transfer).
    public struct Conditions: Sendable, Hashable {
        /// Onboarding finished and dictation has its model: first-run setup has its own downloads and progress.
        public var setupComplete: Bool
        /// A dictation is running, or the dictation recognizer is loading.
        public var dictationActive: Bool
        /// A call is being recorded or processed, or captions are running or starting.
        public var callActive: Bool
        /// A download the user started (running, paused or failed) owns the downloader.
        public var deliveryBusy: Bool
        public var lowPowerMode: Bool
        /// The last background transfer was refused on an expensive or constrained network (hotspot, Low Data Mode).
        public var restrictedNetwork: Bool
        /// Free space on the models volume; nil = unknown (the downloader checks again before downloading).
        public var freeBytes: Int64?

        public init(setupComplete: Bool = true, dictationActive: Bool = false, callActive: Bool = false,
                    deliveryBusy: Bool = false, lowPowerMode: Bool = false, restrictedNetwork: Bool = false,
                    freeBytes: Int64? = nil) {
            self.setupComplete = setupComplete
            self.dictationActive = dictationActive
            self.callActive = callActive
            self.deliveryBusy = deliveryBusy
            self.lowPowerMode = lowPowerMode
            self.restrictedNetwork = restrictedNetwork
            self.freeBytes = freeBytes
        }
    }

    public enum Deferral: String, Sendable, Hashable {
        case setup, busy, session, lowPower, restrictedNetwork, lowDisk
    }

    public enum Decision: Sendable, Hashable {
        /// Every installed pack is current (or only blocked updates are left).
        case upToDate
        case deferred(Deferral)
        case download(InstallPlan)
    }

    /// The manifest may be fetched: not during first-run setup, nor while the user's own download runs. (The
    /// manifest is a few kilobytes: Low Power Mode and expensive networks don't hold it back.)
    public static func canCheck(_ conditions: Conditions) -> Bool {
        conditions.setupComplete && !conditions.deliveryBusy
    }

    /// Updates for what is installed: steps only for packs in `installed` whose version (or this Mac's add-on) differs
    /// in the manifest for `runtime`, never a new pack or a removal. `blocked` lists only installed packs whose newer
    /// version needs a newer app (pack id → minimum app version).
    public static func plan(manifest: PackManifest, installed: InstalledPacks, architecture: String?, appVersion: String,
                            runtime: String?) -> InstallPlan {
        let full = InstallPlan.compute(manifest: manifest, wanted: Set(installed.packs.keys), installed: installed,
                                       architecture: architecture, appVersion: appVersion, runtime: runtime)
        var plan = InstallPlan(steps: full.steps.filter { $0.kind != .install && installed.packs[$0.id] != nil })
        for (id, minimum) in full.blocked {
            guard let current = installed.packs[id], let pack = manifest.pack(id, runtime: runtime),
                  pack.version != current.version else { continue }
            plan.blocked[id] = minimum
        }
        return plan
    }

    /// Whether to start downloading `plan` now.
    public static func decide(_ plan: InstallPlan, conditions: Conditions) -> Decision {
        guard !plan.steps.isEmpty else { return .upToDate }
        if !conditions.setupComplete { return .deferred(.setup) }
        if conditions.deliveryBusy { return .deferred(.busy) }
        if conditions.dictationActive || conditions.callActive { return .deferred(.session) }
        if conditions.lowPowerMode { return .deferred(.lowPower) }
        if conditions.restrictedNetwork { return .deferred(.restrictedNetwork) }
        if let free = conditions.freeBytes, free < plan.requiredFreeBytes { return .deferred(.lowDisk) }
        return .download(plan)
    }

    /// A running background download should stop (keeping its bytes for the next run): a call or captions started,
    /// or Low Power Mode came on. A dictation does not pause it: dictations are short, and the files are only swapped
    /// between sessions (`canSwap`).
    public static func shouldPause(_ conditions: Conditions) -> Deferral? {
        if conditions.callActive { return .session }
        if conditions.lowPowerMode { return .lowPower }
        return nil
    }

    /// Downloaded files of an update may replace the installed ones now: no dictation, recognizer load, call or
    /// captions is using them.
    public static func canSwap(_ conditions: Conditions) -> Bool {
        !conditions.dictationActive && !conditions.callActive
    }
}
