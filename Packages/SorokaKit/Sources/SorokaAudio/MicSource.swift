@preconcurrency import AVFoundation
import AudioToolbox
import Synchronization
import SorokaCore
import SorokaMetrics

/// Microphone feeding a lock-free ring buffer (real-time thread, no allocation). Audio is only delivered while a
/// capture is active. While the engine is running a capture starts instantly and includes `preRoll` of audio recorded
/// *before* the hotkey was pressed; a running input also keeps the system's microphone indicator on, so by default the
/// engine runs only during captures plus `keepWarm` afterwards (`nil` = always on: instant start with pre-roll).
///
/// Thread safety: engine control (graph setup, start/stop, the idle stop, `keepWarm`, `idleMode`) happens under one
/// lock (`control`), so "no capture → stop the input" is atomic against a capture starting on another thread. The
/// capture state has its own lock (taken inside `control` when both are needed, never the other way round). Only the
/// IO block runs on the real-time thread, and it touches nothing but the ring and an atomic.
public final class MicSource: AudioSource, @unchecked Sendable {
    public let preRollSeconds: Double
    public let pollInterval: Duration

    /// How long the input stays on after a capture; `nil` keeps it on permanently.
    public var keepWarm: Duration? {
        get { control.withLock { $0.keepWarm } }
        set { control.withLock { $0.keepWarm = newValue } }
    }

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
    /// `.stop`, 45/49 ms with `.stopPrepared` (≈ `.pause`); 2026-10-07: 73/76, 59/60, 60/65 ms. The IO buffer size
    /// (64…1024 frames) does not matter. Floor: the raw HAL (`AudioDeviceStart` + IOProc) delivers its first sample
    /// ~48 ms after the start, so ~11 ms of the gap is AVAudioEngine; the rest is the device powering up.
    public var idleMode: IdleMode {
        get { control.withLock { $0.idleMode } }
        set { control.withLock { $0.idleMode = newValue } }
    }

    /// Accessed only under `control`.
    private let engine = AVAudioEngine()
    private let control = Mutex(Control())
    /// The running capture (nil = none: the idle stop may turn the input off).
    private let capture = Mutex<RingCapture?>(nil)
    private let idleStop = Mutex<Task<Void, Never>?>(nil)
    /// Host time of the first IO buffer after a cold start (written once by the real-time thread).
    private let firstBuffer = FirstBufferClock()

    private struct Control {
        var keepWarm: Duration? = .seconds(0)
        var idleMode: IdleMode = .stopPrepared
        var graph: Graph?
        /// Bumped by every capture start and keep-warm change: an idle stop scheduled before is void.
        var generation = 0
    }

    private struct Graph {
        var sink: AVAudioSinkNode
        var ring: AudioRingBuffer
        var resampler: StreamingResampler
        var deviceRate: Double
    }

    public init(preRollSeconds: Double = 0.3, pollInterval: Duration = .milliseconds(5)) {
        self.preRollSeconds = preRollSeconds
        self.pollInterval = pollInterval
    }

    deinit {
        engine.stop()
    }

    public static func requestPermission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    /// Builds the audio graph (call once at app launch); starts the input only when `keepWarm == nil`.
    public func warmUp(ioBufferFrames: UInt32 = 256) throws {
        try control.withLock { c in
            let graph = try configure(&c, ioBufferFrames: ioBufferFrames)
            if c.keepWarm == nil { try startEngine(graph) }
        }
    }

    /// Applies a changed `keepWarm` policy: always-on starts the input now, otherwise it stops when idle.
    public func applyKeepWarm() throws {
        try control.withLock { c in
            c.generation += 1
            if c.keepWarm == nil {
                if let graph = c.graph { try startEngine(graph) }
            } else if capture.withLock({ $0 == nil }), engine.isRunning {
                stopEngine(c.idleMode)
            }
        }
    }

    /// Caller holds `control`.
    private func startEngine(_ graph: Graph) throws {
        guard !engine.isRunning else { return }
        graph.ring.skipToEnd()
        let start = Timestamp.now()
        DevProbe.mark(.micStartBegin, at: start)
        try engine.start()
        let started = Timestamp.now()
        DevProbe.mark(.micStartEnd, at: started)
        PerfRecorder.shared.record("mic.engine_start_ms", start.milliseconds(to: started))
    }

    /// Caller holds `control`.
    private func stopEngine(_ mode: IdleMode) {
        switch mode {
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

    /// The audio graph, built on first use. Caller holds `control`.
    private func configure(_ c: inout Control, ioBufferFrames: UInt32) throws -> Graph {
        if let graph = c.graph { return graph }
        let input = engine.inputNode
        input.withAudioUnit { unit in
            guard let unit else { return }
            var frames = ioBufferFrames
            AudioUnitSetProperty(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0,
                                 &frames, UInt32(MemoryLayout<UInt32>.size))
        }
        let format = input.outputFormat(forBus: 0)
        let deviceRate = format.sampleRate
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
        let graph = Graph(sink: sink, ring: ring, resampler: try StreamingResampler(inputRate: deviceRate), deviceRate: deviceRate)
        c.graph = graph
        engine.prepare()
        return graph
    }

    public func shutdown() {
        control.withLock { _ in engine.stop() }
    }

    public func startCapture() async throws -> AsyncStream<AudioChunk> {
        idleStop.withLock { $0?.cancel(); $0 = nil }
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        // Under `control`: a pending idle stop either ran before (the engine is started again here) or sees this
        // capture / the new generation and leaves the input alone.
        try control.withLock { (c: inout Control) throws in try beginCapture(&c, continuation) }
        return stream
    }

    /// Caller holds `control`.
    private func beginCapture(_ c: inout Control, _ continuation: AsyncStream<AudioChunk>.Continuation) throws {
        let graph = try configure(&c, ioBufferFrames: 256)
        c.generation += 1
        let wasRunning = engine.isRunning
        let requested = Timestamp.now()
        if !wasRunning {
            firstBuffer.reset()
            try startEngine(graph)
        }
        // Pre-roll only from a warm input: right after a cold start the ring holds nothing current.
        let preRoll = wasRunning ? graph.ring.latest(Int(preRollSeconds * graph.deviceRate)) : []
        graph.ring.skipToEnd()
        let running = RingCapture(drainer: RingDrainer(ring: graph.ring, resampler: graph.resampler),
                                  continuation: continuation, preRoll: graph.resampler.process(preRoll),
                                  onFirstDelivery: wasRunning ? nil : Self.coldStartMetrics(requested, firstBuffer))
        capture.withLock { $0 = running }
        running.start(pollInterval: pollInterval)
    }

    /// A cold start records start → first samples, and the speech lost before the first IO buffer.
    private static func coldStartMetrics(_ requested: Timestamp, _ firstBuffer: FirstBufferClock) -> @Sendable () -> Void {
        {
            PerfRecorder.shared.record("mic.first_audio_ms", requested.milliseconds(to: .now()))
            // Audio between the request (≈ Fn down) and the first captured sample does not exist: lost speech.
            let host = firstBuffer.value
            if host != 0 {
                PerfRecorder.shared.record("mic.cold_lost_ms", requested.milliseconds(to: .fromAbsolute(host)))
                DevProbe.mark(.firstIOBuffer, at: .fromAbsolute(host))
            }
        }
    }

    public func stopCapture() async {
        guard let running = capture.withLock({ $0 }), await running.stop() else { return }
        let generation = control.withLock { c in
            capture.withLock { if $0 === running { $0 = nil } }
            return c.generation
        }
        scheduleIdleStop(generation: generation)
    }

    /// Turns the input (and the menu-bar microphone indicator) off `keepWarm` after the last capture, unless a capture
    /// started (or the policy changed) meanwhile.
    private func scheduleIdleStop(generation: Int) {
        guard let keepWarm = keepWarm else { return }
        let task = Task { [weak self] in
            try? await Task.sleep(for: keepWarm)
            guard !Task.isCancelled, let self else { return }
            self.control.withLock { c in
                guard c.generation == generation, c.keepWarm != nil, self.capture.withLock({ $0 == nil }),
                      self.engine.isRunning else { return }
                self.stopEngine(c.idleMode)
            }
        }
        idleStop.withLock { $0?.cancel(); $0 = task }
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
