import CoreML
import Foundation

/// How Core ML specializes one function on load (`MLOptimizationHints.specializationStrategy`).
///
/// `.fastPrediction` roughly doubles or triples a cold Neural Engine compile (M4, 2026-10-09: GigaAM 5 buckets
/// 133 vs 52 s, Parakeet 4 functions 190 vs 71 s) and bought nothing measurable on the ANE: with the default strategy
/// the GigaAM 5 s bucket (back to back, and every 320 ms at utility priority as the partials run) and Parakeet's
/// streaming window (back to back, and every 560 ms, as live captions called it) stay within 2.5 % (3 + 3 processes,
/// interleaved, 2026-10-09), and cold compiles are shorter. So every Neural Engine load uses the default strategy;
/// CPU-only loads (decoder/joint steps, Silero, the CPU bridge) keep `.fastPrediction`, where it pays (decoder step
/// 0.04 vs 0.2 ms in the dictation pattern) and compiling costs nothing. `SOROKA_COREML_SPECIALIZATION=fast|default`
/// applies one strategy to every load (A/B).
public enum CoreMLSpecialization: String, Sendable, CaseIterable {
    case fastPrediction = "fast"
    case standard = "default"

    /// `SOROKA_COREML_SPECIALIZATION`, when set to a known value.
    static var override: Self? {
        ProcessInfo.processInfo.environment["SOROKA_COREML_SPECIALIZATION"].flatMap(Self.init(rawValue:))
    }

    /// The strategy for a model loaded on `units`: `.fastPrediction` on the CPU only, the default strategy on the
    /// Neural Engine (every function: buckets, streaming windows, single-function models).
    static func policy(units: MLComputeUnits, override: Self? = override) -> Self {
        if let override { return override }
        return units == .cpuOnly ? .fastPrediction : .standard
    }

    func apply(to configuration: MLModelConfiguration) {
        guard self == .fastPrediction else { return }
        configuration.optimizationHints.specializationStrategy = .fastPrediction
        configuration.optimizationHints.reshapeFrequency = .infrequent
    }
}
