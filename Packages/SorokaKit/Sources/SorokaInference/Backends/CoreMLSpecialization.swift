import CoreML
import Foundation

/// How Core ML specializes one function on load (`MLOptimizationHints.specializationStrategy`), per function.
///
/// `.fastPrediction` roughly doubles or triples a cold Neural Engine compile (M4, 2026-10-09: GigaAM 5 buckets
/// 133 vs 52 s, Parakeet 4 functions 190 vs 71 s). Where it pays: Parakeet's streaming window called after idle
/// (captions: P50 13 vs 38 ms with 300 ms between calls) and CPU step models (decoder step 0.04 vs 0.2 ms in the
/// dictation pattern, part 1). The offline buckets measured the same either way in perf-dictation (RU encoder
/// P50 16.7–16.9 ms, EN Fn↑ → text 48.5–51 ms, two runs each). `policy` keeps it where latency is felt and compiles
/// the rest with the default strategy. `SOROKA_COREML_SPECIALIZATION=fast|default` applies one strategy to every load
/// (A/B); `SOROKA_COREML_FAST_BUCKET_SECONDS` moves the bucket threshold.
public enum CoreMLSpecialization: String, Sendable, CaseIterable {
    case fastPrediction = "fast"
    case standard = "default"

    /// `SOROKA_COREML_SPECIALIZATION`, when set to a known value.
    static var override: Self? {
        ProcessInfo.processInfo.environment["SOROKA_COREML_SPECIALIZATION"].flatMap(Self.init(rawValue:))
    }

    /// The strategy for `function` of a model loaded on `units`:
    /// - CPU-only loads (decoder/joint steps, Silero, the CPU bridge): fast (compiling costs nothing there);
    /// - Neural Engine: fast for streaming windows (`*stream*`: captions, partials), single-function models (`main`:
    ///   Smart Turn, Nemotron) and offline buckets up to `fastBucketSeconds` (5 s: most dictation segments and tails;
    ///   kept fast as a hedge, part 1 once measured its encoder at 15 vs 6 ms without it); longer buckets default.
    static func policy(function: String, units: MLComputeUnits, override: Self? = override) -> Self {
        if let override { return override }
        guard units != .cpuOnly else { return .fastPrediction }
        guard let seconds = bucketSeconds(function) else { return .fastPrediction }
        return seconds <= fastBucketSeconds ? .fastPrediction : .standard
    }

    /// Longest offline bucket compiled with `.fastPrediction`; `SOROKA_COREML_FAST_BUCKET_SECONDS` overrides (A/B: 0 =
    /// every bucket default, 30 = every bucket fast; streaming windows, `main` and CPU loads stay fast).
    static let fastBucketSeconds = ProcessInfo.processInfo.environment["SOROKA_COREML_FAST_BUCKET_SECONDS"].flatMap(Int.init)
        ?? defaultFastBucketSeconds
    static let defaultFastBucketSeconds = 5

    /// Length of an offline encoder bucket from its function name (`encoder_15s` → 15); nil for anything else
    /// (streaming windows such as `encoder_stream_560ms`, `main`, `decoder`).
    static func bucketSeconds(_ function: String) -> Int? {
        guard !function.contains("stream"), function.hasSuffix("s"), let underscore = function.lastIndex(of: "_") else { return nil }
        return Int(function[function.index(after: underscore)...].dropLast())
    }

    func apply(to configuration: MLModelConfiguration) {
        guard self == .fastPrediction else { return }
        configuration.optimizationHints.specializationStrategy = .fastPrediction
        configuration.optimizationHints.reshapeFrequency = .infrequent
    }
}
