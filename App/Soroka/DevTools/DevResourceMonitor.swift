#if DEBUG
import Foundation
import Observation
import SorokaMetrics
import Synchronization

/// Samples the process (CPU per thread group, memory, thermal state, power) at 4 Hz on its own named thread
/// ("soroka.dev.sampler", so its own cost shows up in the panel). One sample ≈ 0.1 ms.
@MainActor @Observable
final class DevResourceMonitor {
    static let hz = 4.0
    /// Last 2 minutes.
    static let window = 480

    private(set) var loads: [ProcessLoad] = []
    private var thread: Thread?
    private var running = Running()

    private final class Running: Sendable {
        let flag = Atomic<Bool>(false)
    }

    func start() {
        guard thread == nil else { return }
        let running = Running()
        running.flag.store(true, ordering: .relaxed)
        self.running = running
        let interval = 1 / Self.hz
        let thread = Thread { [weak self] in
            var previous = ProcessSampler.sample()
            while running.flag.load(ordering: .relaxed) {
                Thread.sleep(forTimeInterval: interval)
                let next = ProcessSampler.sample()
                let load = ProcessSampler.delta(from: previous, to: next)
                previous = next
                Task { @MainActor [weak self] in self?.append(load) }
            }
        }
        thread.name = "soroka.dev.sampler"
        thread.qualityOfService = .utility
        thread.start()
        self.thread = thread
    }

    func stop() {
        running.flag.store(false, ordering: .relaxed)
        thread = nil
    }

    private func append(_ load: ProcessLoad) {
        loads.append(load)
        if loads.count > Self.window { loads.removeFirst(loads.count - Self.window) }
    }

    var latest: ProcessLoad? { loads.last }

    /// CPU during a session: average / max process CPU% and CPU% per thread group (averaged over its samples).
    func summary(since date: Date) -> [String: Double] {
        let window = loads.filter { $0.time >= date }
        guard !window.isEmpty else { return [:] }
        var out: [String: Double] = [
            "cpu_avg_pct": window.map(\.cpuPercent).reduce(0, +) / Double(window.count),
            "cpu_max_pct": window.map(\.cpuPercent).max() ?? 0,
            "footprint_mb": Double(window.last!.footprintBytes) / 1_048_576,
        ]
        var groups: [String: Double] = [:]
        for load in window { for (g, v) in load.cpuPercentByGroup { groups[g, default: 0] += v } }
        for (g, v) in groups { out["cpu_pct[\(g)]"] = v / Double(window.count) }
        return out
    }
}
#endif
