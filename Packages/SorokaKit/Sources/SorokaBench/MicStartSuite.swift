import Foundation
import SorokaAudio
import SorokaMetrics

/// Microphone cold start, as in on-demand dictation (input off between captures): each cycle starts a capture on a
/// stopped input, waits for audio, stops it and checks that the input device is idle again.
/// `mic.engine_start_ms` = the input's start call, `mic.first_audio_ms` = request → first samples delivered,
/// `mic.cold_lost_ms` = request → first captured sample (speech in this gap is lost; no pre-roll from a cold input),
/// `mic.output_running` = share of captures during which the default *output* device ran too,
/// `mic.idle_device_running` = share of idle gaps with the input still running (the menu-bar indicator).
/// `--level-seconds N` (default 3) ends each backend/mode with one N-second capture and prints its length, RMS and
/// peak (dBFS) to check the audio itself. Needs microphone permission for the terminal; no audio is stored or printed.
///   soroka-bench mic-start [--backend avengine|avengine-input|auhal|all] [--idle stop|stop-prepared|pause|all]
///                          [--cycles 10] [--gap 1.0] [--io 256] [--level-seconds 3]
///   soroka-bench mic-start --compare avengine,auhal [--compare-seconds 3]   same audio through two backends
@available(macOS 27, *)
enum MicStartSuite {
    static func run(_ args: Arguments) async throws {
        if args.string("compare") != nil { return try await compare(args) }
        let modes: [MicSource.IdleMode] = args.string("idle", default: "all") == "all"
            ? MicSource.IdleMode.allCases : [MicSource.IdleMode(rawValue: args.string("idle", default: "stop"))].compactMap { $0 }
        let backendArg = args.string("backend", default: MicSource.Backend.default.rawValue)
        let backends: [MicSource.Backend] = backendArg == "all"
            ? MicSource.Backend.allCases : [MicSource.Backend(rawValue: backendArg)].compactMap { $0 }
        guard !backends.isEmpty, !modes.isEmpty else {
            throw BenchError.missingArgument("--backend avengine|avengine-input|auhal|all, --idle stop|stop-prepared|pause|all")
        }
        let cycles = args.int("cycles", default: 10)
        let gap = args.double("gap", default: 1.0)
        let io = UInt32(args.int("io", default: 256))
        let levelSeconds = args.double("level-seconds", default: 3)
        let dir = try Output.directory(args, suite: "mic-start")
        var all: [String: LatencyHistogram.Summary] = [:]
        for backend in backends {
            for mode in modes {
                let mic = MicSource(backend: backend)
                mic.idleMode = mode
                mic.keepWarm = .zero
                PerfRecorder.shared.reset()
                try mic.warmUp(ioBufferFrames: io)
                var heard = 0, idleRunning = 0, outputRunning = 0
                for cycle in 0...cycles {
                    if cycle == 1 { PerfRecorder.shared.reset() } // cycle 0: first start after launch
                    let stream = try await mic.startCapture()
                    var samples = 0
                    for await chunk in stream {
                        samples += chunk.samples.count
                        if chunk.samples.contains(where: { $0 != 0 }) { heard += 1; break }
                        if samples > 16_000 { break }
                    }
                    if MicHAL.defaultOutputDevice().map(MicHAL.isRunningSomewhere) == true { outputRunning += 1 }
                    await mic.stopCapture()
                    try await Task.sleep(for: .milliseconds(300))
                    if mic.inputDeviceRunning { idleRunning += 1 }
                    try await Task.sleep(for: .seconds(gap))
                }
                let level = levelSeconds > 0 ? try await self.level(mic, seconds: levelSeconds) : nil
                mic.shutdown()
                PerfRecorder.shared.record("mic.idle_device_running", Double(idleRunning) / Double(cycles + 1))
                PerfRecorder.shared.record("mic.output_running", Double(outputRunning) / Double(cycles + 1))
                PerfRecorder.shared.record("mic.non_silent", Double(heard) / Double(cycles + 1))
                let tag = "\(backend.rawValue)/\(mode.rawValue)"
                print("backend \(backend.rawValue), idle mode \(mode.rawValue) (io \(io) frames):")
                if let level {
                    print(String(format: "  level: %.2f s captured in %.1f s, RMS %.1f dBFS, peak %.1f dBFS",
                                 level.seconds, levelSeconds, level.rms, level.peak))
                }
                let metrics = PerfRecorder.shared.snapshot()
                Output.printSummary(metrics)
                for (key, value) in metrics { all["\(key)[\(tag)]"] = value }
            }
        }
        let report = PerfReport(suite: "mic-start", environment: Output.environment(args),
                                labels: ["io_frames": String(io), "cycles": String(cycles),
                                         "backends": backends.map(\.rawValue).joined(separator: ",")],
                                metrics: all)
        try report.write(to: dir.appending(path: "perf.json"))
    }

    /// Same audio through two backends at once: both open the default input, capture `seconds` together, and the
    /// two 16 kHz signals are compared (RMS each, best normalized correlation within ±100 ms and its lag). The same
    /// device samples through the same resampler should correlate ≈ 1. Nothing is kept.
    ///   soroka-bench mic-start --compare avengine,auhal [--compare-seconds 3]
    static func compare(_ args: Arguments) async throws {
        let names = args.string("compare", default: "avengine,auhal").split(separator: ",").map(String.init)
        let backends = names.compactMap(MicSource.Backend.init(rawValue:))
        guard backends.count == 2 else { throw BenchError.missingArgument("--compare <backend>,<backend>") }
        let seconds = args.double("compare-seconds", default: 3)
        let mics = backends.map { MicSource(preRollSeconds: 0, backend: $0) }
        var streams: [AsyncStream<AudioChunk>] = []
        for mic in mics { streams.append(try await mic.startCapture()) }
        let collectors = streams.map { stream in
            Task { var all: [Float] = []; for await chunk in stream { all += chunk.samples }; return all }
        }
        try await Task.sleep(for: .seconds(seconds))
        for mic in mics { await mic.stopCapture() }
        let a = await collectors[0].value, b = await collectors[1].value
        for mic in mics { mic.shutdown() }
        func rms(_ x: ArraySlice<Float>) -> Double { (x.reduce(0) { $0 + Double($1 * $1) } / Double(max(x.count, 1))).squareRoot() }
        func db(_ x: Double) -> Double { x > 0 ? 20 * log10(x) : -200 }
        // Skip the first 0.2 s (the two starts are not simultaneous), compare 1 s windows at lags within ±100 ms.
        let start = 3_200, window = min(16_000, min(a.count, b.count) - start - 1_600)
        guard window > 1_600 else { throw BenchError.missingArgument("capture too short to compare") }
        var best = (lag: 0, r: -1.0)
        let x = a[start..<start + window]
        for lag in -1_600...1_600 {
            let y = b[(start + lag)..<(start + lag + window)]
            var sxy = 0.0, sxx = 0.0, syy = 0.0
            for (p, q) in zip(x, y) {
                sxy += Double(p) * Double(q); sxx += Double(p) * Double(p); syy += Double(q) * Double(q)
            }
            let r = sxy / max((sxx * syy).squareRoot(), 1e-12)
            if r > best.r { best = (lag, r) }
        }
        print(String(format: "%@: %.2f s, RMS %.1f dBFS;  %@: %.2f s, RMS %.1f dBFS;  correlation %.4f at lag %.1f ms",
                     names[0], Double(a.count) / 16_000, db(rms(a[...])), names[1], Double(b.count) / 16_000,
                     db(rms(b[...])), best.r, Double(best.lag) / 16))
    }

    /// One capture of `seconds`: how much 16 kHz audio arrived and its RMS / peak level (nothing is kept).
    private static func level(_ mic: MicSource, seconds: Double) async throws -> (seconds: Double, rms: Double, peak: Double) {
        let stream = try await mic.startCapture()
        let collector = Task {
            var count = 0, sumSquares = 0.0, peak: Float = 0
            for await chunk in stream {
                count += chunk.samples.count
                for s in chunk.samples {
                    sumSquares += Double(s * s)
                    peak = max(peak, abs(s))
                }
            }
            return (count, sumSquares, peak)
        }
        try await Task.sleep(for: .seconds(seconds))
        await mic.stopCapture()
        let (count, sumSquares, peak) = await collector.value
        func db(_ x: Double) -> Double { x > 0 ? 20 * log10(x) : -200 }
        return (Double(count) / 16_000, db((sumSquares / Double(max(count, 1))).squareRoot()), db(Double(peak)))
    }
}
