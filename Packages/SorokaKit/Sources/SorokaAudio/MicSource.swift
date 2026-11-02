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
/// rate, a Bluetooth headset's stream changing rate under the engine as it enters its call profile): the default-input
/// listener and the input unit's own configuration change mark the graph stale and, after a short debounce,
/// `MicDevicePlan` decides. Idle: the graph is rebuilt for the new device right away (or before the
/// next capture). Mid-capture: the graph is rebuilt and restarted on the new device and the *same* stream continues
/// (sample positions keep counting; the audio during the switch, tens of ms, is missing). If that fails or no input
/// device is left, the capture ends cleanly: what was captured is delivered and the stream finishes (dictation then
/// inserts what it heard; a call keeps the other side). That is the safer choice than stopping silently: a call keeps
/// «Я» on the new device, and no failure leaves a stopped input behind a capture that never ends.
///
/// No audio at all `hardware.silenceTimeout` into a capture (AirPods switching to their headset profile can leave
/// AVAudioEngine running without IO, and only a new engine recovers): the graph is rebuilt and the same stream
/// continues; if the new one is silent too, `onNoInput` tells the app (the capture keeps waiting for audio). Audio that
/// is only zeros (a muted input, volume at zero, the lid closed, no permission) is `onDigitalSilence`: a real room is
/// never exact zeros, so a user who just says nothing is not reported, nor are the zeros a noise suppressor sends in
/// the pauses once the input has given sound.
///
/// Thread safety: input control (graph setup, start/stop, the idle stop, device changes, `keepWarm`)
/// happens under one lock (`control`), so "no capture → stop the input" is atomic against a capture starting on
/// another thread. The capture state has its own lock (taken inside `control` when both are needed, never the other
/// way round). Only the IO callback runs on the real-time thread, and it touches nothing but the ring and an atomic.
public final class MicSource: AudioSource, @unchecked Sendable {
    public let preRollSeconds: Double
    public let pollInterval: Duration

    /// How long the input stays on after a capture; `nil` keeps it on permanently.
    public var keepWarm: Duration? {
        get { control.withLock { $0.keepWarm } }
        set { control.withLock { $0.keepWarm = newValue } }
    }

    /// Called once per capture when the input delivers nothing even after a rebuild (any thread).
    public var onNoInput: (@Sendable () -> Void)? {
        get { noInput.withLock { $0 } }
        set { noInput.withLock { $0 = newValue } }
    }

    /// Called when a capture's input has given only zeros for `hardware.zeroWindow` and no sound before (with the
    /// likely cause), and when sound comes after that (nil); only on a change (any thread).
    public var onDigitalSilence: (@Sendable (MicSilenceCause?) -> Void)? {
        get { digitalSilence.withLock { $0 } }
        set { digitalSilence.withLock { $0 = newValue } }
    }

    /// Records from the Mac's own microphone while the default input is a Bluetooth headset (music in the headset
    /// keeps its quality, no profile switch delay). Off: the system's default input. Changing it applies before the
    /// next capture (now when idle).
    public var preferBuiltIn: Bool {
        get { control.withLock { $0.preferBuiltIn } }
        set {
            guard control.withLock({ c in defer { c.preferBuiltIn = newValue }; return c.preferBuiltIn != newValue }) else { return }
            deviceChanged(build: nil)
        }
    }

    /// The user's order of microphones (UIDs, top first): the first connected one is recorded, and plugging in or
    /// unplugging one switches to the new first (mid-capture too). nil or none connected: the default input
    /// (`preferBuiltIn`). Changing it applies before the next capture (now when idle).
    public var ranking: [String]? {
        get { control.withLock { $0.ranking } }
        set {
            guard control.withLock({ c in defer { c.ranking = newValue }; return c.ranking != newValue }) else { return }
            deviceChanged(build: nil)
        }
    }

    private let hardware: MicHardware
    private let noInput = Mutex<(@Sendable () -> Void)?>(nil)
    private let digitalSilence = Mutex<(@Sendable (MicSilenceCause?) -> Void)?>(nil)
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
        var preferBuiltIn = false
        var ranking: [String]?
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
        /// Rebuilds for a changed stream rate since the last capture start (capped: a device whose rate never settles
        /// must not rebuild in a loop).
        var formatRebuilds = 0
    }

    private struct Graph {
        var input: any MicInput
        var resampler: StreamingResampler
        /// The device this graph was built for (nil: unknown).
        var signature: MicDeviceSignature?
    }

    public convenience init(preRollSeconds: Double = 0.3, pollInterval: Duration = .milliseconds(5)) {
        self.init(preRollSeconds: preRollSeconds, pollInterval: pollInterval, hardware: .system)
    }

    init(preRollSeconds: Double, pollInterval: Duration, hardware: MicHardware) {
        self.preRollSeconds = preRollSeconds
        self.pollInterval = pollInterval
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
                graph.input.stop()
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

    /// The device the microphone graph records from (nil: none built yet).
    public var device: AudioDeviceID? { control.withLock { $0.graph?.signature?.device } }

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
        let signature = hardware.currentDevice(c.preferBuiltIn, c.ranking)
        let context = MicInputContext(ioBufferFrames: c.ioBufferFrames, firstBuffer: firstBuffer,
                                      onReconfigure: { [weak self] in self?.deviceChanged(build: build) },
                                      device: signature?.device)
        let input = try hardware.makeInput(context)
        let graph = Graph(input: input, resampler: try StreamingResampler(inputRate: input.sampleRate), signature: signature)
        c.graph = graph
        c.stale = false
        return graph
    }

    /// The device's stream runs at another rate than `graph` was connected with: AirPods entering their call profile
    /// went 48 → 24 kHz under a started engine, which then never delivered a buffer (its nominal rate, in the
    /// signature, stayed the same). Unknown rate: no.
    private func formatChanged(_ graph: Graph) -> Bool {
        guard let device = graph.signature?.device, let rate = hardware.streamRate(device) else { return false }
        return rate != graph.input.sampleRate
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
        // The input also follows the lid (closed: not the built-in microphone), which sends no event.
        if let graph = c.graph, graph.signature != hardware.currentDevice(c.preferBuiltIn, c.ranking) || formatChanged(graph) {
            c.stale = true
        }
        let graph = try configure(&c)
        c.generation += 1
        c.formatRebuilds = 0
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
        watchForSilence(running, ring: graph.input.ring, since: graph.input.ring.totalWritten, rebuilt: false,
                        bluetooth: graph.signature?.bluetooth ?? false)
        watchForZeros(running, ring: graph.input.ring, since: graph.input.ring.totalWritten)
    }

    /// Every `zeroCheckInterval` of `running`: the newest `zeroWindow` of input only zeros → `onDigitalSilence(cause)`,
    /// sound again → `onDigitalSilence(nil)`. Only an input that has given no sound at all in this capture is reported:
    /// a noise suppressor (Krisp, NVIDIA Broadcast) or a hard noise gate sends exact zeros in the pauses of a working
    /// microphone (the price: an input muted mid-dictation goes unreported). Reads the ring's newest samples without
    /// consuming them (not the real-time thread); a graph rebuilt meanwhile is judged on its own samples.
    private func watchForZeros(_ running: RingCapture, ring: AudioRingBuffer, since: Int) {
        let hardware = hardware
        Task { [weak self] in
            var base = (ring: ObjectIdentifier(ring), written: since)
            var checked = since
            var heard = false
            var silent = false
            while true {
                try? await Task.sleep(for: hardware.zeroCheckInterval)
                guard let self, self.capture.withLock({ $0 === running }) else { return }
                guard let graph = self.control.withLock({ $0.graph }) else { continue }
                let ring = graph.input.ring
                if base.ring != ObjectIdentifier(ring) {
                    base = (ObjectIdentifier(ring), ring.totalWritten)
                    checked = base.written
                    heard = false
                }
                let seconds = graph.signature?.bluetooth == true ? hardware.bluetoothZeroWindow : hardware.zeroWindow
                let window = Int(seconds * graph.input.sampleRate)
                let written = ring.totalWritten
                guard written - base.written >= window else { continue }
                // Everything since the last check (at least the window): a late tick skips no sound.
                let fresh = ring.latest(max(window, written - checked))
                checked = written
                let zeros = !fresh.suffix(window).contains { abs($0) > 1e-6 }
                heard = heard || fresh.contains { abs($0) > 1e-6 }
                if silent, !zeros {
                    silent = false
                    self.digitalSilence.withLock { $0 }?(nil)
                }
                guard zeros, !silent, !heard else { continue }
                silent = true
                let cause = hardware.silenceCause(graph.signature?.device)
                PerfRecorder.shared.record("mic.zeros", 1)
                micLog.error("only zeros from the input (\(String(describing: cause), privacy: .public))")
                self.digitalSilence.withLock { $0 }?(cause)
            }
        }
    }

    /// Checks `silenceTimeout` from now that `ring` got audio for `running`; silent → rebuild once, then `onNoInput`.
    /// A device change that already replaced the graph ends the watch (that graph is a fresh one).
    /// A Bluetooth headset gets `bluetoothSilenceTimeout`: a rebuild during its profile switch only starts it over.
    private func watchForSilence(_ running: RingCapture, ring: AudioRingBuffer, since: Int, rebuilt: Bool, bluetooth: Bool) {
        let timeout = bluetooth ? hardware.bluetoothSilenceTimeout : hardware.silenceTimeout
        Task { [weak self] in
            try? await Task.sleep(for: timeout)
            guard let self else { return }
            let report = self.control.withLock { c -> Bool in
                guard self.capture.withLock({ $0 === running }), let graph = c.graph, graph.input.ring === ring,
                      ring.totalWritten == since else { return false }
                guard !rebuilt else { return true }
                PerfRecorder.shared.record("mic.silent_restart", 1)
                micLog.error("no audio \(timeout, privacy: .public) into the capture, rebuilding the input")
                guard let fresh = self.restart(running, &c) else { return false }
                self.watchForSilence(running, ring: fresh.input.ring, since: fresh.input.ring.totalWritten, rebuilt: true,
                                     bluetooth: fresh.signature?.bluetooth ?? false)
                return false
            }
            guard report else { return }
            let kind = (self.control.withLock { $0.graph?.signature?.device }).map(self.hardware.kind) ?? "other"
            micLog.error("still no audio after rebuilding the input (\(kind, privacy: .public))")
            PerfRecorder.shared.record("mic.no_input", 1)
            PerfRecorder.shared.record("mic.no_input_" + kind, 1)
            self.onNoInput?()
        }
    }

    /// Rebuilds the graph on the current device and continues `running`'s stream from it; on failure ends the
    /// capture. Caller holds `control`.
    private func restart(_ running: RingCapture, _ c: inout Control) -> Graph? {
        // The old input goes only once the new one runs: released first, AirPods left their call profile and the new
        // input asked for it again (another second without audio, the music jumping; 2026-11-03).
        let old = c.graph
        c.graph = nil
        defer { old?.input.teardown() }
        do {
            let rebuilt = try configure(&c)
            try startInput(rebuilt)
            running.switchSource(to: RingDrainer(ring: rebuilt.input.ring, resampler: rebuilt.resampler))
            return rebuilt
        } catch {
            micLog.error("restart on the new device failed, ending the capture: \(error.localizedDescription, privacy: .public)")
            PerfRecorder.shared.record("mic.device_change_failed", 1)
            dropGraph(&c)
            end(running)
            return nil
        }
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
    /// started (or the policy changed) meanwhile. A Bluetooth headset right away: the music stays in call quality while
    /// its input runs, and the system keeps that profile 2 s after the input stops anyway (coreaudiod «HFP shim …
    /// After 2sec», 2026-11-03), so a quick next dictation still finds it.
    private func scheduleIdleStop(generation: Int) {
        guard let keepWarm = keepWarm else { return }
        let bluetooth = control.withLock { $0.graph?.signature?.bluetooth ?? false }
        let task = Task { [weak self] in
            if !bluetooth { try? await Task.sleep(for: keepWarm) }
            guard !Task.isCancelled, let self else { return }
            self.control.withLock { c in
                guard c.generation == generation, c.keepWarm != nil, self.capture.withLock({ $0 == nil }),
                      let graph = c.graph, graph.input.isRunning else { return }
                graph.input.stop()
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
        let current = hardware.currentDevice(c.preferBuiltIn, c.ranking)
        let formatChanged = c.formatRebuilds < 2 && formatChanged(graph)
        let action = MicDevicePlan.action(built: graph.signature, current: current, capturing: running != nil,
                                          inputRunning: graph.input.isRunning, alwaysOn: c.keepWarm == nil,
                                          reconfigured: reconfigured, formatChanged: formatChanged)
        if action != .none || reconfigured {
            micLog.info("""
                device change: \(String(describing: graph.signature), privacy: .public) → \
                \(String(describing: current), privacy: .public), connected at \(graph.input.sampleRate) Hz, \
                running \(graph.input.isRunning), reconfigured \(reconfigured), capturing \(running != nil), action \
                \(String(describing: action), privacy: .public)
                """)
        }
        if action != .none { PerfRecorder.shared.record("mic.device_change", 1) }
        if formatChanged, action == .rebuild || action == .rebuildAndResume {
            c.formatRebuilds += 1
            PerfRecorder.shared.record("mic.format_rebuild", 1)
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
            // The rebuilt input is watched like a fresh capture: silent → one more rebuild, then `onNoInput`.
            guard let running, let fresh = restart(running, &c) else { break }
            watchForSilence(running, ring: fresh.input.ring, since: fresh.input.ring.totalWritten, rebuilt: false,
                            bluetooth: fresh.signature?.bluetooth ?? false)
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
    var makeInput: @Sendable (MicInputContext) throws -> any MicInput
    /// The input to record from now (`MicSource.preferBuiltIn`, `MicSource.ranking`).
    var currentDevice: @Sendable (_ preferBuiltIn: Bool, _ ranking: [String]?) -> MicDeviceSignature?
    /// Starts listening for default-input changes; returns the cancel.
    var watchDefaultInput: @Sendable (@escaping @Sendable () -> Void) -> (@Sendable () -> Void)?
    /// Quiet time after the last device event before reconciling.
    var debounce: Duration
    /// A capture with no audio this long rebuilds its input; generous, since a Bluetooth headset switching to its
    /// headset profile is slow to deliver the first buffer.
    var silenceTimeout: Duration = .seconds(1)
    /// The same for a Bluetooth headset: its first buffer comes only after its profile switch (AirPods Pro: 0.7–3.4 s).
    var bluetoothSilenceTimeout: Duration = .seconds(5)
    /// Only zeros this long (seconds of input) → `MicSource.onDigitalSilence`.
    var zeroWindow: Double = 0.5
    /// The same for a Bluetooth headset: AirPods send zeros for the first ≈ 0.8 s of their call profile (2026-11-03).
    var bluetoothZeroWindow: Double = 2
    var zeroCheckInterval: Duration = .milliseconds(250)
    /// Why the input records zeros (nil: the device is unknown).
    var silenceCause: @Sendable (AudioDeviceID?) -> MicSilenceCause = { $0.map(MicHAL.silenceCause) ?? .unknown }
    /// The rate the device's input stream delivers now (nil: unknown).
    var streamRate: @Sendable (AudioDeviceID) -> Double? = MicHAL.inputStreamRate
    /// builtin | bluetooth | wired | virtual | other (telemetry of a silent input).
    var kind: @Sendable (AudioDeviceID) -> String = MicHAL.kind

    static let system = Self(
        // A Bluetooth headset on a bare AUHAL (`HALMicInput`), everything else on the engine.
        makeInput: { context in
            if let device = context.device, MicHAL.isBluetooth(device) { return try HALMicInput(context) }
            return try EngineMicInput(context)
        },
        currentDevice: { MicHAL.currentSignature(preferBuiltIn: $0, ranking: $1) },
        // The default input, and devices coming and going (a microphone higher in the user's order plugged in).
        watchDefaultInput: { handler in
            guard let listener = HALPropertyListener(object: AudioObjectID(kAudioObjectSystemObject),
                                                     selector: kAudioHardwarePropertyDefaultInputDevice,
                                                     queue: DispatchQueue(label: "com.grshn.soroka.mic.device"), handler: handler)
            else { return nil }
            let devices = MicHAL.watchDevices(handler)
            return {
                listener.cancel()
                devices?()
            }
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
