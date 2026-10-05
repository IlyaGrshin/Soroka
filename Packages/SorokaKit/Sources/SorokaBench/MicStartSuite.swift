import Foundation
import SorokaAudio
import SorokaMetrics

/// Microphone cold start, as in on-demand dictation (input off between captures): each cycle starts a capture on a
/// stopped input, waits for audio, stops it and checks that the input device is idle again.
/// `mic.engine_start_ms` = `AVAudioEngine.start()`, `mic.first_audio_ms` = request → first samples delivered,
/// `mic.cold_lost_ms` = request → first captured sample (speech in this gap is lost; no pre-roll from a cold input).
/// Needs microphone permission for the terminal; no audio is stored or printed (only whether it was non-silent).
///   soroka-bench mic-start [--idle stop|stop-prepared|pause|all] [--cycles 10] [--gap 1.0] [--io 256]
enum MicStartSuite {
    static func run(_ args: Arguments) async throws {
        let modes: [MicSource.IdleMode] = args.string("idle", default: "all") == "all"
            ? MicSource.IdleMode.allCases : [MicSource.IdleMode(rawValue: args.string("idle", default: "stop"))].compactMap { $0 }
        let cycles = args.int("cycles", default: 10)
        let gap = args.double("gap", default: 1.0)
        let io = UInt32(args.int("io", default: 256))
        let dir = try Output.directory(args, suite: "mic-start")
        var all: [String: LatencyHistogram.Summary] = [:]
        for mode in modes {
            let mic = MicSource()
            mic.idleMode = mode
            mic.keepWarm = .zero
            PerfRecorder.shared.reset()
            try mic.warmUp(ioBufferFrames: io)
            var heard = 0, idleRunning = 0
            for cycle in 0...cycles {
                if cycle == 1 { PerfRecorder.shared.reset() } // cycle 0: first start after launch
                let stream = try await mic.startCapture()
                var samples = 0
                for await chunk in stream {
                    samples += chunk.samples.count
                    if chunk.samples.contains(where: { $0 != 0 }) { heard += 1; break }
                    if samples > 16_000 { break }
                }
                await mic.stopCapture()
                try await Task.sleep(for: .milliseconds(300))
                if mic.inputDeviceRunning { idleRunning += 1 }
                try await Task.sleep(for: .seconds(gap))
            }
            mic.shutdown()
            PerfRecorder.shared.record("mic.idle_device_running", Double(idleRunning) / Double(cycles + 1))
            PerfRecorder.shared.record("mic.non_silent", Double(heard) / Double(cycles + 1))
            print("idle mode \(mode.rawValue) (io \(io) frames):")
            let metrics = PerfRecorder.shared.snapshot()
            Output.printSummary(metrics)
            for (key, value) in metrics { all["\(key)[\(mode.rawValue)]"] = value }
        }
        let report = PerfReport(suite: "mic-start", environment: Output.environment(args),
                                labels: ["io_frames": String(io), "cycles": String(cycles)], metrics: all)
        try report.write(to: dir.appending(path: "perf.json"))
    }
}
