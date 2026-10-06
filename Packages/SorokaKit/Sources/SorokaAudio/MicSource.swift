@preconcurrency import AVFoundation
import AudioToolbox
import OSLog
import Synchronization
import SorokaCore
import SorokaMetrics

/// Microphone feeding a lock-free ring buffer (real-time thread, no allocation). Audio is only delivered while a
/// capture is active. While the input is running a capture starts instantly and includes `preRoll` of audio recorded
/// *before* the hotkey was pressed; a running input also keeps the system's microphone indicator on, so by default the
/// input runs only during captures plus `keepWarm` afterwards (`nil` = always on: instant start with pre-roll).
///
/// Device changes (AirPods or a USB mic connected, the default input changed in System Settings, the device switching
/// rate): the default-input listener and the input unit's own configuration change mark the graph stale and, after a
/// short debounce, `MicDevicePlan` decides. Idle: the graph is rebuilt for the new device right away (or before the
/// next capture). Mid-capture: the graph is rebuilt and restarted on the new device and the *same* stream continues
/// (sample positions keep counting; the audio during the switch, tens of ms, is missing). If that fails or no input
/// device is left, the capture ends cleanly: what was captured is delivered and the stream finishes (dictation then
/// inserts what it heard; a call keeps the other side). That is the safer choice than stopping silently: a call keeps
/// «Я» on the new device, and no failure leaves a stopped input behind a capture that never ends.
///
/// Thread safety: input control (graph setup, start/stop, the idle stop, device changes, `keepWarm`, `idleMode`)
/// happens under one lock (`control`), so "no capture → stop the input" is atomic against a capture starting on
/// another thread. The capture state has its own lock (taken inside `control` when both are needed, never the other
/// way round). Only the IO callback runs on the real-time thread, and it touches nothing but the ring and an atomic.
public final class MicSource: AudioSource, @unchecked Sendable {
    public let preRollSeconds: Double
    public let pollInterval: Duration
    public let backend: Backend

    /// How the microphone is opened.
    public enum Backend: String, Sendable, CaseIterable {
        /// `AVAudioEngine` input node as macOS configures it: a private aggregate of the default input and the default
        /// output device, so the output device runs during every capture too.
        case engine = "avengine"
        /// `AVAudioEngine` with its input unit bound to the default input device only (no aggregate, output idle).
        case engineInput = "avengine-input"
        /// An input-only AUHAL unit (`kAudioUnitSubType_HALOutput`, output IO off) feeding the ring directly.
        case hal = "auhal"

        /// The app's choice. `soroka-bench mic-start --backend all`, 3 interleaved rounds × 20 cycles (MacBook Air,
        /// 2026-10-07): speech lost at a cold start, stop-prepared, P50/P95 `.engine` 53.1/58.1 ms, `.engineInput`
        /// 30.4/31.3, `.hal` 31.6/50.5 (noisier). Same samples in all three (correlation 0.9995).
        public static let `default`: Backend = .engineInput
    }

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
        /// `AVAudioEngine.pause()`: stops IO, keeps everything allocated (AUHAL: same as `.stopPrepared`).
        case pause
    }
    /// Built-in mic (`soroka-bench mic-start`, 20 cycles), `.engine` backend: speech lost at a cold start P50/P95
    /// 59/65 ms with `.stop`, 45/49 ms with `.stopPrepared` (≈ `.pause`); 2026-10-07: 73/76, 59/60, 60/65 ms. The IO
    /// buffer size (64…1024 frames) does not matter. With `.engineInput` (no aggregate with the output device) all
    /// three modes give ≈ 31/31 ms (2026-10-07).
    public var idleMode: IdleMode {
        get { control.withLock { $0.idleMode } }
        set { control.withLock { $0.idleMode = newValue } }
    }

    private let hardware: MicHardware
    private let control = Mutex(Control())
    /// The running capture (nil = none: the idle stop may turn the input off).
    private let capture = Mutex<RingCapture?>(nil)
    private let idleStop = Mutex<Task<Void, Never>?>(nil)
    /// Removes the default-input listener.
    private let stopWatching = Mutex<(@Sendable () -> Void)?>(nil)
    /// Host time of the first IO buffer after a cold start (written once by the real-time thread).
    private let firstBuffer = FirstBufferClock()

    private struct Control {
        var keepWarm: Duration? = .seconds(0)
        var idleMode: IdleMode = .stopPrepared
        var ioBufferFrames: UInt32 = 256
        var graph: Graph?
        /// Bumped by every capture start and keep-warm change: an idle stop scheduled before is void.
        var generation = 0
        /// Bumped by every graph build: a configuration change reported by an input that is gone is ignored.
        var build = 0
        /// The graph must be rebuilt before the next capture.
        var stale = false
        /// A device change waits for its debounced reconcile (a capture starting meanwhile reconciles first).
        var pending = false
        var reconfigured = false
        var changes = 0
    }

    private struct Graph {
        var input: any MicInput
        var resampler: StreamingResampler
        /// The device this graph was built for (nil: unknown).
        var signature: MicDeviceSignature?
    }

    public convenience init(preRollSeconds: Double = 0.3, pollInterval: Duration = .milliseconds(5),
                            backend: Backend = .default) {
        self.init(preRollSeconds: preRollSeconds, pollInterval: pollInterval, backend: backend, hardware: .system)
    }

    init(preRollSeconds: Double, pollInterval: Duration, backend: Backend, hardware: MicHardware) {
        self.preRollSeconds = preRollSeconds
        self.pollInterval = pollInterval
        self.backend = backend
        self.hardware = hardware
        let cancel = hardware.watchDefaultInput { [weak self] in self?.deviceChanged(build: nil) }
        stopWatching.withLock { $0 = cancel }
    }

    deinit {
        stopWatching.withLock { $0?() }
        control.withLock { $0.graph?.input.teardown() }
    }

    public static func requestPermission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    /// Builds the audio graph (call once at app launch); starts the input only when `keepWarm == nil`.
    public func warmUp(ioBufferFrames: UInt32 = 256) throws {
        try control.withLock { c in
            c.ioBufferFrames = ioBufferFrames
            let graph = try configure(&c)
            if c.keepWarm == nil { try startInput(graph) }
        }
    }

    /// Applies a changed `keepWarm` policy: always-on starts the input now, otherwise it stops when idle.
    public func applyKeepWarm() throws {
        try control.withLock { c in
            c.generation += 1
            if c.keepWarm == nil {
                if let graph = c.graph { try startInput(graph) }
            } else if capture.withLock({ $0 == nil }), let graph = c.graph, graph.input.isRunning {
                graph.input.stop(c.idleMode)
            }
        }
    }

    /// Caller holds `control`.
    private func startInput(_ graph: Graph) throws {
        guard !graph.input.isRunning else { return }
        graph.input.ring.skipToEnd()
        let start = Timestamp.now()
        DevProbe.mark(.micStartBegin, at: start)
        try graph.input.start()
        let started = Timestamp.now()
        DevProbe.mark(.micStartEnd, at: started)
        PerfRecorder.shared.record("mic.engine_start_ms", start.milliseconds(to: started))
    }

    /// Whether the input device is running (IO active in any process ⇒ the menu-bar microphone indicator is on).
    public var inputDeviceRunning: Bool {
        MicHAL.defaultInputDevice().map(MicHAL.isRunningSomewhere) ?? false
    }

    /// The audio graph, built on first use and after a device change. Caller holds `control`.
    private func configure(_ c: inout Control) throws -> Graph {
        if c.pending { reconcile(&c) }
        if let graph = c.graph, !c.stale { return graph }
        dropGraph(&c)
        c.build += 1
        let build = c.build
        let signature = hardware.currentDevice()
        let context = MicInputContext(ioBufferFrames: c.ioBufferFrames, firstBuffer: firstBuffer,
                                      onReconfigure: { [weak self] in self?.deviceChanged(build: build) },
                                      device: signature?.device)
        let input = try hardware.makeInput(backend, context)
        let graph = Graph(input: input, resampler: try StreamingResampler(inputRate: input.sampleRate), signature: signature)
        c.graph = graph
        c.stale = false
        return graph
    }

    /// Caller holds `control`.
    private func dropGraph(_ c: inout Control) {
        c.graph?.input.teardown()
        c.graph = nil
    }

    /// Stops the input and releases the graph (the next capture builds it again).
    public func shutdown() {
        control.withLock { dropGraph(&$0) }
    }

    public func startCapture() async throws -> AsyncStream<AudioChunk> {
        idleStop.withLock { $0?.cancel(); $0 = nil }
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        // Under `control`: a pending idle stop either ran before (the input is started again here) or sees this
        // capture / the new generation and leaves the input alone.
        try control.withLock { (c: inout Control) throws in try beginCapture(&c, continuation) }
        return stream
    }

    /// Caller holds `control`.
    private func beginCapture(_ c: inout Control, _ continuation: AsyncStream<AudioChunk>.Continuation) throws {
        let graph = try configure(&c)
        c.generation += 1
        let wasRunning = graph.input.isRunning
        let requested = Timestamp.now()
        if !wasRunning {
            firstBuffer.reset()
            try startInput(graph)
        }
        // Pre-roll only from a warm input: right after a cold start the ring holds nothing current.
        let preRoll = wasRunning ? graph.input.ring.latest(Int(preRollSeconds * graph.input.sampleRate)) : []
        graph.input.ring.skipToEnd()
        let running = RingCapture(drainer: RingDrainer(ring: graph.input.ring, resampler: graph.resampler),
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
                      let graph = c.graph, graph.input.isRunning else { return }
                graph.input.stop(c.idleMode)
            }
        }
        idleStop.withLock { $0?.cancel(); $0 = task }
    }

    // MARK: Device changes

    /// The default input changed (`build == nil`) or graph `build`'s unit reported a configuration change. Called on
    /// a HAL listener queue or a notification thread, never the real-time one. Bursts (AirPods connecting send
    /// several) are coalesced: one reconcile `hardware.debounce` after the last event.
    func deviceChanged(build: Int?) {
        let change = control.withLock { c -> Int? in
            if let build {
                guard build == c.build, c.graph != nil else { return nil } // an input already thrown away
                c.reconfigured = true
            }
            c.pending = true
            c.changes += 1
            return c.changes
        }
        guard let change else { return }
        let debounce = hardware.debounce
        Task { [weak self] in
            try? await Task.sleep(for: debounce)
            guard let self else { return }
            self.control.withLock { c in
                guard c.changes == change, c.pending else { return }
                self.reconcile(&c)
            }
        }
    }

    /// Applies pending device changes now (tests; the app goes through the debounce).
    func reconcileNow() {
        control.withLock { c in if c.pending { reconcile(&c) } }
    }

    /// Caller holds `control`.
    private func reconcile(_ c: inout Control) {
        c.pending = false
        let reconfigured = c.reconfigured
        c.reconfigured = false
        guard let graph = c.graph else { return }
        let running = capture.withLock { $0 }
        let current = hardware.currentDevice()
        let action = MicDevicePlan.action(built: graph.signature, current: current, capturing: running != nil,
                                          inputRunning: graph.input.isRunning, alwaysOn: c.keepWarm == nil,
                                          reconfigured: reconfigured)
        if action != .none {
            PerfRecorder.shared.record("mic.device_change", 1)
            micLog.info("""
                device change: \(String(describing: graph.signature), privacy: .public) → \
                \(String(describing: current), privacy: .public), capturing \(running != nil), action \
                \(String(describing: action), privacy: .public)
                """)
        }
        switch action {
        case .none:
            break
        case .markStale:
            c.stale = true
        case .rebuild:
            dropGraph(&c)
            do {
                let rebuilt = try configure(&c)
                if c.keepWarm == nil { try startInput(rebuilt) }
            } catch {
                micLog.error("rebuild failed: \(error.localizedDescription, privacy: .public)")
                PerfRecorder.shared.record("mic.device_change_failed", 1)
            }
        case .rebuildAndResume:
            guard let running else { break }
            dropGraph(&c)
            do {
                let rebuilt = try configure(&c)
                try startInput(rebuilt)
                running.switchSource(to: RingDrainer(ring: rebuilt.input.ring, resampler: rebuilt.resampler))
            } catch {
                micLog.error("restart on the new device failed, ending the capture: \(error.localizedDescription, privacy: .public)")
                PerfRecorder.shared.record("mic.device_change_failed", 1)
                dropGraph(&c)
                end(running)
            }
        case .endCapture:
            dropGraph(&c)
            if let running { end(running) }
        }
    }

    /// Ends a capture whose device is gone: delivers what was captured and finishes its stream. Caller holds `control`.
    private func end(_ running: RingCapture) {
        running.finishNow()
        capture.withLock { if $0 === running { $0 = nil } }
    }
}

/// What `MicSource` needs from the system (tests substitute a fake input and device).
struct MicHardware: Sendable {
    var makeInput: @Sendable (MicSource.Backend, MicInputContext) throws -> any MicInput
    /// The default input now.
    var currentDevice: @Sendable () -> MicDeviceSignature?
    /// Starts listening for default-input changes; returns the cancel.
    var watchDefaultInput: @Sendable (@escaping @Sendable () -> Void) -> (@Sendable () -> Void)?
    /// Quiet time after the last device event before reconciling.
    var debounce: Duration

    static let system = Self(
        makeInput: { backend, context in
            switch backend {
            case .engine: try EngineMicInput(context, pinDevice: false)
            case .engineInput: try EngineMicInput(context, pinDevice: true)
            case .hal: try HALMicInput(context)
            }
        },
        currentDevice: { MicHAL.currentSignature() },
        watchDefaultInput: { handler in
            guard let listener = HALPropertyListener(object: AudioObjectID(kAudioObjectSystemObject),
                                                     selector: kAudioHardwarePropertyDefaultInputDevice, handler: handler)
            else { return nil }
            return { listener.cancel() }
        },
        debounce: .milliseconds(150))
}

private let micLog = Logger(subsystem: "com.grshn.soroka", category: "mic")

/// One host time shared with the real-time IO thread (lock-free).
final class FirstBufferClock: Sendable {
    private let hostTime = Atomic<UInt64>(0)

    var value: UInt64 { hostTime.load(ordering: .acquiring) }
    func reset() { hostTime.store(0, ordering: .releasing) }
    func noteIfUnset(_ time: UInt64) {
        guard time != 0 else { return }
        _ = hostTime.compareExchange(expected: 0, desired: time, ordering: .acquiringAndReleasing)
    }
}
