/// P50/P95 budgets from the plan ("Технические метрики"), targets for Apple M4 on AC power.
/// The perf gate fails when a measured P95 exceeds its budget.
public struct Budget: Sendable, Codable, Equatable {
    public var p50: Double
    public var p95: Double
}

public enum PerfBudgets {
    public static let all: [Metric: Budget] = [
        .hotkeyLatency: Budget(p50: 2, p95: 5),
        .firstBufferLatency: Budget(p50: 15, p95: 30),
        .captureTail: Budget(p50: 15, p95: 25),
        .asrTail: Budget(p50: 80, p95: 150),
        .postProcess: Budget(p50: 2, p95: 5),
        .insert: Budget(p50: 15, p95: 30),
        .endToEnd: Budget(p50: 150, p95: 300),
        .endToEndVisible: Budget(p50: 150, p95: 300),
        .modelLoad: Budget(p50: 150, p95: 300),
    ]
}
