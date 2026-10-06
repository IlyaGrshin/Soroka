import Foundation
import Synchronization
import Testing
@testable import SorokaAudio

/// Device changes of the microphone without hardware: `MicDevicePlan` (pure) and `MicSource` driven through a fake
/// input and a fake default device.
@Suite struct MicDeviceTests {
    static let builtIn = MicDeviceSignature(device: 85, sampleRate: 48_000)
    static let airPods = MicDeviceSignature(device: 120, sampleRate: 24_000)

    // MARK: MicDevicePlan

    @Test func noGraphNeedsNothing() {
        #expect(MicDevicePlan.action(built: nil, current: Self.airPods, capturing: false, inputRunning: false,
                                     alwaysOn: false, reconfigured: true) == .none)
    }

    @Test func idleNewDeviceRebuildsNow() {
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.airPods, capturing: false, inputRunning: false,
                                     alwaysOn: false, reconfigured: false) == .rebuild)
        // Same device, new rate (a headset entering its call profile).
        let resampled = MicDeviceSignature(device: 85, sampleRate: 16_000)
        #expect(MicDevicePlan.action(built: Self.builtIn, current: resampled, capturing: false, inputRunning: false,
                                     alwaysOn: false, reconfigured: true) == .rebuild)
    }

    @Test func idleSameDevice() {
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.builtIn, capturing: false, inputRunning: false,
                                     alwaysOn: false, reconfigured: false) == .none)
        // The unit reported a change but the device is the same: rebuild lazily, never in a loop.
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.builtIn, capturing: false, inputRunning: false,
                                     alwaysOn: false, reconfigured: true) == .markStale)
        // Always-on input stopped by the change: bring it back now.
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.builtIn, capturing: false, inputRunning: false,
                                     alwaysOn: true, reconfigured: true) == .rebuild)
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.builtIn, capturing: false, inputRunning: true,
                                     alwaysOn: true, reconfigured: false) == .none)
    }

    @Test func idleWithoutDeviceWaits() {
        #expect(MicDevicePlan.action(built: Self.builtIn, current: nil, capturing: false, inputRunning: false,
                                     alwaysOn: true, reconfigured: false) == .markStale)
    }

    @Test func captureFollowsTheDevice() {
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.airPods, capturing: true, inputRunning: true,
                                     alwaysOn: false, reconfigured: false) == .rebuildAndResume)
        // Same device but the engine stopped itself (configuration change): restart.
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.builtIn, capturing: true, inputRunning: false,
                                     alwaysOn: false, reconfigured: true) == .rebuildAndResume)
        // Still running on the same device: leave the capture alone.
        #expect(MicDevicePlan.action(built: Self.builtIn, current: Self.builtIn, capturing: true, inputRunning: true,
                                     alwaysOn: false, reconfigured: true) == .none)
        #expect(MicDevicePlan.action(built: Self.builtIn, current: nil, capturing: true, inputRunning: false,
                                     alwaysOn: false, reconfigured: false) == .endCapture)
    }

    // MARK: MicSource with a fake input

    @Test func idleChangeRebuildsWithoutStartingTheInput() async throws {
        let rig = Rig()
        let mic = rig.source()
        try mic.warmUp()
        #expect(rig.inputs.count == 1)
        rig.device = Self.airPods
        rig.rate = 24_000
        mic.deviceChanged(build: nil)
        mic.reconcileNow()
        #expect(rig.inputs.count == 2)
        #expect(rig.inputs[0].tornDown)
        #expect(rig.inputs[1].sampleRate == 24_000)
        #expect(!rig.inputs[1].isRunning) // keepWarm 0: the microphone stays off
        // The next capture uses the new input without another rebuild.
        let stream = try await mic.startCapture()
        #expect(rig.inputs.count == 2)
        #expect(rig.inputs[1].isRunning)
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func alwaysOnInputRestartsOnTheNewDevice() throws {
        let rig = Rig()
        let mic = rig.source()
        mic.keepWarm = nil
        try mic.warmUp()
        #expect(rig.inputs[0].isRunning)
        rig.device = Self.airPods
        mic.deviceChanged(build: nil)
        mic.reconcileNow()
        #expect(rig.inputs[0].tornDown)
        #expect(rig.inputs[1].isRunning)
    }

    @Test func captureContinuesOnTheNewDevice() async throws {
        let rig = Rig()
        let mic = rig.source()
        let stream = try await mic.startCapture()
        let collected = Task { await Self.collect(stream) }
        rig.inputs[0].write(count: 1_600, value: 0.25)
        rig.device = Self.airPods
        mic.deviceChanged(build: nil)
        mic.reconcileNow()
        #expect(rig.inputs.count == 2)
        #expect(rig.inputs[0].tornDown)
        #expect(rig.inputs[1].isRunning)
        rig.inputs[1].write(count: 800, value: 0.5)
        await mic.stopCapture()
        let chunks = await collected.value
        let samples = chunks.flatMap(\.samples)
        #expect(samples.count == 2_400)
        #expect(samples.prefix(1_600).allSatisfy { $0 == 0.25 })
        #expect(samples.suffix(800).allSatisfy { $0 == 0.5 })
        // One stream, positions keep counting across the switch.
        var position = 0
        for chunk in chunks {
            #expect(chunk.startSample == position)
            position += chunk.samples.count
        }
    }

    @Test func failedRestartEndsTheCaptureCleanly() async throws {
        let rig = Rig()
        let mic = rig.source()
        let stream = try await mic.startCapture()
        let collected = Task { await Self.collect(stream) }
        rig.inputs[0].write(count: 1_600, value: 0.25)
        rig.device = Self.airPods
        rig.failStart = true
        mic.deviceChanged(build: nil)
        mic.reconcileNow()
        // The stream finishes on its own with what was captured; stopping it afterwards is harmless.
        let samples = await collected.value.flatMap(\.samples)
        #expect(samples.count == 1_600)
        await mic.stopCapture()
        // The device works again: the next capture builds a fresh input.
        rig.failStart = false
        let next = try await mic.startCapture()
        #expect(rig.inputs.last?.isRunning == true)
        await mic.stopCapture()
        for await _ in next {}
    }

    @Test func lostInputDeviceEndsTheCapture() async throws {
        let rig = Rig()
        let mic = rig.source()
        let stream = try await mic.startCapture()
        let collected = Task { await Self.collect(stream) }
        rig.inputs[0].write(count: 320, value: 0.1)
        rig.device = nil
        mic.deviceChanged(build: nil)
        mic.reconcileNow()
        #expect(await collected.value.flatMap(\.samples).count == 320)
        #expect(rig.inputs[0].tornDown)
        await mic.stopCapture()
    }

    @Test func benignReconfigureIsLazyAndStaleInputsAreIgnored() async throws {
        let rig = Rig()
        let mic = rig.source()
        try mic.warmUp()
        // The unit reports a change on the same device: no rebuild now…
        rig.inputs[0].reconfigure()
        mic.reconcileNow()
        #expect(rig.inputs.count == 1)
        // …but before the next capture.
        let stream = try await mic.startCapture()
        #expect(rig.inputs.count == 2)
        await mic.stopCapture()
        for await _ in stream {}
        // A late report from the input that was thrown away changes nothing.
        rig.inputs[0].reconfigure()
        mic.reconcileNow()
        let again = try await mic.startCapture()
        #expect(rig.inputs.count == 2)
        await mic.stopCapture()
        for await _ in again {}
    }

    @Test func burstOfEventsReconcilesOnce() async throws {
        let rig = Rig(debounce: .milliseconds(30))
        let mic = rig.source()
        try mic.warmUp()
        rig.device = Self.airPods
        for _ in 0..<5 { mic.deviceChanged(build: nil) }
        try await Task.sleep(for: .milliseconds(300))
        #expect(rig.inputs.count == 2)
    }

    static func collect(_ stream: AsyncStream<AudioChunk>) async -> [AudioChunk] {
        var chunks: [AudioChunk] = []
        for await chunk in stream { chunks.append(chunk) }
        return chunks
    }
}

/// Fake hardware: a settable default device and inputs that the test feeds by hand.
private final class Rig: @unchecked Sendable {
    private let lock = NSLock()
    private var _device: MicDeviceSignature? = MicDeviceTests.builtIn
    private var _inputs: [FakeInput] = []
    private var _failStart = false
    private var _rate: Double = 16_000
    let debounce: Duration

    init(debounce: Duration = .seconds(60)) { self.debounce = debounce }

    var device: MicDeviceSignature? {
        get { lock.withLock { _device } }
        set { lock.withLock { _device = newValue } }
    }
    var inputs: [FakeInput] { lock.withLock { _inputs } }
    var failStart: Bool {
        get { lock.withLock { _failStart } }
        set { lock.withLock { _failStart = newValue } }
    }
    /// Rate of the next input (16 kHz keeps sample counts exact).
    var rate: Double {
        get { lock.withLock { _rate } }
        set { lock.withLock { _rate = newValue } }
    }

    func source() -> MicSource {
        let hardware = MicHardware(
            makeInput: { [self] _, context in
                let input = FakeInput(context: context, sampleRate: rate, rig: self)
                lock.withLock { _inputs.append(input) }
                return input
            },
            currentDevice: { [self] in device },
            watchDefaultInput: { _ in nil },
            debounce: debounce)
        return MicSource(preRollSeconds: 0, pollInterval: .milliseconds(2), backend: .engine, hardware: hardware)
    }
}

private final class FakeInput: MicInput, @unchecked Sendable {
    let ring: AudioRingBuffer
    let sampleRate: Double
    private let context: MicInputContext
    private unowned let rig: Rig
    private(set) var isRunning = false
    private(set) var tornDown = false

    init(context: MicInputContext, sampleRate: Double, rig: Rig) {
        self.context = context
        self.sampleRate = sampleRate
        self.rig = rig
        ring = AudioRingBuffer(capacity: Int(sampleRate) * 2)
    }

    func start() throws {
        if rig.failStart { throw CancellationError() }
        isRunning = true
    }

    func stop(_ mode: MicSource.IdleMode) { isRunning = false }
    func teardown() {
        isRunning = false
        tornDown = true
    }

    /// The "real-time thread": constant samples into the ring.
    func write(count: Int, value: Float) {
        let samples = [Float](repeating: value, count: count)
        samples.withUnsafeBufferPointer { ring.write($0) }
    }

    func reconfigure() { context.onReconfigure() }
}
