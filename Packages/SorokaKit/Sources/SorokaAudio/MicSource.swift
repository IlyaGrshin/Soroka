@preconcurrency import AVFoundation
import AudioToolbox
import Synchronization
import SorokaCore
import SorokaMetrics

/// Microphone feeding a lock-free ring buffer (real-time thread, no allocation). Audio is only delivered while a
/// capture is active. While the engine is running a capture starts instantly and includes `preRoll` of audio recorded
/// *before* the hotkey was pressed; a running input also keeps the system's microphone indicator on, so by default the
/// engine runs only during captures plus `keepWarm` afterwards (`nil` = always on: instant start with pre-roll).
public final class MicSource: AudioSource, @unchecked Sendable {
    public let preRollSeconds: Double
    public let pollInterval: Duration
    /// How long the input stays on after a capture; `nil` keeps it on permanently.
    public var keepWarm: Duration? = .seconds(0)

    /// What "off" means between captures. The input device stops (microphone indicator off) in every mode; they
    /// differ in what stays allocated, i.e. how fast the next capture starts (`soroka-bench mic-start`).
    public enum IdleMode: String, Sendable, CaseIterable {
        /// `AVAudioEngine.stop()`: releases the prepared IO unit; the next start re-initializes it.
        case stop
        /// `stop()` then `prepare()`: the IO unit is initialized again right away, only its IO is stopped.
        case stopPrepared = "stop-prepared"
        /// `AVAudioEngine.pause()`: stops IO, keeps everything allocated.
        case pause
    }
    /// M4, built-in mic (`soroka-bench mic-start`, 20 cycles): speech lost at a cold start P50/P95 59/65 ms with
    /// `.stop`, 45/49 ms with `.stopPrepared` (≈ `.pause`); the IO buffer size (64…1024 frames) does not matter.
    public var idleMode: IdleMode = .stopPrepared
    private let idleStop = Mutex<Task<Void, Never>?>(nil)

    private let engine = AVAudioEngine()
    private var sink: AVAudioSinkNode?
    private var ring: AudioRingBuffer?
    private var resampler: StreamingResampler?
    private var deviceRate: Double = 48_000
    private let capture = Mutex<CaptureState?>(nil)
    /// Host time of the first IO buffer after a cold start (written once by the real-time thread).
    private let firstBuffer = FirstBufferClock()

    private struct CaptureState {
        var continuation: AsyncStream<AudioChunk>.Continuation
        var task: Task<Void, Never>
        var delivered: Int
        /// Set for a cold start: the first delivered audio records `mic.first_audio_ms` (start → first samples).
        var coldStartAt: Timestamp?
    }

    public init(preRollSeconds: Double = 0.3, pollInterval: Duration = .milliseconds(5)) {
        self.preRollSeconds = preRollSeconds
        self.pollInterval = pollInterval
    }

    public static func requestPermission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    /// Builds the audio graph (call once at app launch); starts the input only when `keepWarm == nil`.
    public func warmUp(ioBufferFrames: UInt32 = 256) throws {
        try configure(ioBufferFrames: ioBufferFrames)
        if keepWarm == nil { try startEngine() }
    }

    /// Applies a changed `keepWarm` policy: always-on starts the input now, otherwise it stops when idle.
    public func applyKeepWarm() throws {
        if keepWarm == nil { try startEngine() } else if capture.withLock({ $0 == nil }), engine.isRunning { stopEngine() }
    }

    private func startEngine() throws {
        guard !engine.isRunning else { return }
        ring?.skipToEnd()
        let start = Timestamp.now()
        DevProbe.mark(.micStartBegin, at: start)
        try engine.start()
        let started = Timestamp.now()
        DevProbe.mark(.micStartEnd, at: started)
        PerfRecorder.shared.record("mic.engine_start_ms", start.milliseconds(to: started))
    }

    private func stopEngine() {
        switch idleMode {
        case .stop: engine.stop()
        case .stopPrepared:
            engine.stop()
            engine.prepare()
        case .pause: engine.pause()
        }
    }

    /// Whether the input device is running (IO active in any process ⇒ the menu-bar microphone indicator is on).
    public var inputDeviceRunning: Bool {
        var device = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &device) == noErr
        else { return false }
        var running: UInt32 = 0
        size = UInt32(MemoryLayout<UInt32>.size)
        address.mSelector = kAudioDevicePropertyDeviceIsRunningSomewhere
        guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &running) == noErr else { return false }
        return running != 0
    }

    private func configure(ioBufferFrames: UInt32) throws {
        guard sink == nil else { return }
        let input = engine.inputNode
        input.withAudioUnit { unit in
            guard let unit else { return }
            var frames = ioBufferFrames
            AudioUnitSetProperty(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0,
                                 &frames, UInt32(MemoryLayout<UInt32>.size))
        }
        let format = input.outputFormat(forBus: 0)
        deviceRate = format.sampleRate
        let ring = AudioRingBuffer(capacity: Int(deviceRate * 30))
        let firstBuffer = firstBuffer
        let sink = AVAudioSinkNode { timestamp, frameCount, audioBufferList in
            // Real-time thread: copy channel 0 into the ring (and note the first buffer's time), nothing else.
            firstBuffer.noteIfUnset(timestamp.pointee.mHostTime)
            let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: audioBufferList))
            guard let first = buffers.first, let data = first.mData else { return noErr }
            ring.write(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Float.self), count: Int(frameCount)))
            return noErr
        }
        engine.attach(sink)
        try engine.connectNode(input, to: sink, format: AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: deviceRate,
                                                                  channels: 1, interleaved: false))
        self.ring = ring
        self.sink = sink
        self.resampler = try StreamingResampler(inputRate: deviceRate)
        engine.prepare()
    }

    public func shutdown() {
        engine.stop()
    }

    public func startCapture() async throws -> AsyncStream<AudioChunk> {
        if sink == nil { try configure(ioBufferFrames: 256) }
        idleStop.withLock { $0?.cancel(); $0 = nil }
        let wasRunning = engine.isRunning
        let requested = Timestamp.now()
        if !wasRunning {
            firstBuffer.reset()
            try startEngine()
        }
        guard let ring, let resampler else { throw SorokaError.audio("Microphone not started") }
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()

        // Pre-roll only from a warm input: right after a cold start the ring holds nothing current.
        let preRoll = wasRunning ? ring.latest(Int(preRollSeconds * deviceRate)) : []
        ring.skipToEnd()
        let first = resampler.process(preRoll)

        let pollInterval = pollInterval
        let task = Task.detached(priority: .userInitiated) { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: pollInterval)
                self?.drain(ring: ring, resampler: resampler)
            }
        }
        capture.withLock { $0 = CaptureState(continuation: continuation, task: task, delivered: 0,
                                             coldStartAt: wasRunning ? nil : requested) }
        if !first.isEmpty { deliver(first) }
        return stream
    }

    public func stopCapture() async {
        guard let state = capture.withLock({ $0 }) else { return }
        state.task.cancel()
        if let ring, let resampler { drain(ring: ring, resampler: resampler) }
        capture.withLock { $0 = nil }
        state.continuation.finish()
        scheduleIdleStop()
    }

    /// Turns the input (and the menu-bar microphone indicator) off `keepWarm` after the last capture.
    private func scheduleIdleStop() {
        guard let keepWarm else { return }
        let task = Task { [weak self] in
            try? await Task.sleep(for: keepWarm)
            guard !Task.isCancelled, let self, self.capture.withLock({ $0 == nil }) else { return }
            self.stopEngine()
        }
        idleStop.withLock { $0?.cancel(); $0 = task }
    }

    private func drain(ring: AudioRingBuffer, resampler: StreamingResampler) {
        let raw = ring.readAvailable()
        guard !raw.isEmpty else { return }
        let samples = resampler.process(raw)
        if !samples.isEmpty { deliver(samples) }
    }

    private func deliver(_ samples: [Float]) {
        let coldStart = capture.withLock { state -> Timestamp? in
            guard let s = state else { return nil }
            s.continuation.yield(AudioChunk(samples: samples, startSample: s.delivered))
            state?.delivered += samples.count
            state?.coldStartAt = nil
            return s.coldStartAt
        }
        if let coldStart {
            PerfRecorder.shared.record("mic.first_audio_ms", coldStart.milliseconds(to: .now()))
            // Audio between the request (≈ Fn down) and the first captured sample does not exist: lost speech.
            let host = firstBuffer.value
            if host != 0 {
                PerfRecorder.shared.record("mic.cold_lost_ms", coldStart.milliseconds(to: .fromAbsolute(host)))
                DevProbe.mark(.firstIOBuffer, at: .fromAbsolute(host))
            }
        }
    }
}

/// One host time shared with the real-time IO thread (lock-free).
private final class FirstBufferClock: Sendable {
    private let hostTime = Atomic<UInt64>(0)

    var value: UInt64 { hostTime.load(ordering: .acquiring) }
    func reset() { hostTime.store(0, ordering: .releasing) }
    func noteIfUnset(_ time: UInt64) {
        guard time != 0 else { return }
        _ = hostTime.compareExchange(expected: 0, desired: time, ordering: .acquiringAndReleasing)
    }
}
