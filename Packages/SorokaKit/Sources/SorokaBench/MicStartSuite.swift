import Foundation
import SorokaAudio
import SorokaMetrics

/// Microphone cold start, as in on-demand dictation (input off between captures): each cycle starts a capture on a
/// stopped input, waits for audio, stops it and checks that the input device is idle again.
/// `mic.engine_start_ms` = the input's start call, `mic.first_audio_ms` = request → first samples delivered,
/// `mic.cold_lost_ms` = request → first captured sample (speech in this gap is lost; no pre-roll from a cold input),
/// `mic.output_running` = share of captures during which the default *output* device ran too,
/// `mic.idle_device_running` = share of idle gaps with the input still running (the menu-bar indicator).
/// `--level-seconds N` (default 3) ends the run with one N-second capture and prints its length, RMS and peak (dBFS)
/// to check the audio itself. Needs microphone permission for the terminal; no audio is stored or printed.
///   soroka-bench mic-start [--cycles 10] [--gap 1.0] [--io 256] [--level-seconds 3]
enum MicStartSuite {
    static func run(_ args: Arguments) async throws {
        let cycles = args.int("cycles", default: 10)
        let gap = args.double("gap", default: 1.0)
        let io = UInt32(args.int("io", default: 256))
        let levelSeconds = args.double("level-seconds", default: 3)
        let dir = try Output.directory(args, suite: "mic-start")
        let mic = MicSource()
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
        print("io \(io) frames:")
        if let level {
            print(String(format: "  level: %.2f s captured in %.1f s, RMS %.1f dBFS, peak %.1f dBFS",
                         level.seconds, levelSeconds, level.rms, level.peak))
        }
        let metrics = PerfRecorder.shared.snapshot()
        Output.printSummary(metrics)
        let report = PerfReport(suite: "mic-start", environment: Output.environment(args),
                                labels: ["io_frames": String(io), "cycles": String(cycles)], metrics: metrics)
        try report.write(to: dir.appending(path: "perf.json"))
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
