import CoreAudio
import Foundation
import Synchronization
import Testing
@testable import SorokaAudio

/// Device changes of the microphone without hardware: `MicDevicePlan` (pure) and `MicSource` driven through a fake
/// input and a fake default device.
@Suite struct MicDeviceTests {
    static let builtIn = MicDeviceSignature(device: 85, sampleRate: 48_000)
    static let airPods = MicDeviceSignature(device: 120, sampleRate: 24_000)
    static let headset = MicDeviceSignature(device: 130, sampleRate: 24_000, bluetooth: true)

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

    @Test func streamRateChangeRebuilds() {
        // AirPods entering their call profile: same device and nominal rate, the engine "running", no buffers.
        #expect(MicDevicePlan.action(built: Self.headset, current: Self.headset, capturing: true, inputRunning: true,
                                     alwaysOn: false, reconfigured: true, formatChanged: true) == .rebuildAndResume)
        #expect(MicDevicePlan.action(built: Self.headset, current: Self.headset, capturing: false, inputRunning: false,
                                     alwaysOn: false, reconfigured: true, formatChanged: true) == .markStale)
        #expect(MicDevicePlan.action(built: Self.headset, current: Self.headset, capturing: false, inputRunning: true,
                                     alwaysOn: true, reconfigured: true, formatChanged: true) == .rebuild)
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
        try await Self.waitUntil { rig.inputs.count >= 2 }
        try await Task.sleep(for: .milliseconds(100)) // a second reconcile would have rebuilt again by now
        #expect(rig.inputs.count == 2)
    }

    @Test func preferBuiltInRecordsFromTheMacWhileAHeadsetIsTheDefault() async throws {
        let rig = Rig()
        rig.device = Self.headset
        let mic = rig.source()
        try mic.warmUp()
        #expect(rig.inputs[0].context.device == Self.headset.device)
        mic.preferBuiltIn = true
        mic.reconcileNow()
        #expect(rig.inputs.count == 2)
        #expect(rig.inputs[1].context.device == Self.builtIn.device)
        // Back to the system's choice: the headset again.
        mic.preferBuiltIn = false
        let stream = try await mic.startCapture()
        #expect(rig.inputs.last?.context.device == Self.headset.device)
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func headsetChangingRateMidCaptureRebuildsAndContinues() async throws {
        let rig = Rig()
        rig.device = Self.headset
        rig.rate = 48_000
        rig.streamRate = 48_000
        let mic = rig.source()
        let stream = try await mic.startCapture()
        let collected = Task { await Self.collect(stream) }
        // The profile switch: the stream goes to another rate under the running engine, which reports a change.
        rig.streamRate = 16_000
        rig.rate = 16_000
        rig.inputs[0].reconfigure()
        mic.reconcileNow()
        #expect(rig.inputs.count == 2)
        #expect(rig.inputs[0].tornDown)
        #expect(rig.inputs[1].isRunning && rig.inputs[1].sampleRate == 16_000)
        rig.inputs[1].write(count: 1_600, value: 0.5)
        // The new engine reports a change of its own once started: its rate matches, so no further rebuild.
        rig.inputs[1].reconfigure()
        mic.reconcileNow()
        #expect(rig.inputs.count == 2)
        await mic.stopCapture()
        #expect(await collected.value.flatMap(\.samples).count == 1_600)
    }

    @Test func idleInputAtAStaleRateIsRebuiltBeforeTheCapture() async throws {
        let rig = Rig()
        rig.streamRate = 16_000
        let mic = rig.source()
        try mic.warmUp()
        rig.streamRate = 48_000
        rig.rate = 48_000
        let stream = try await mic.startCapture()
        #expect(rig.inputs.count == 2)
        #expect(rig.inputs[1].isRunning && rig.inputs[1].sampleRate == 48_000)
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func rateThatNeverSettlesRebuildsTwiceAtMost() async throws {
        let rig = Rig()
        rig.streamRate = 24_000 // every input is built at 16 kHz: always "changed"
        let mic = rig.source()
        let stream = try await mic.startCapture() // the start itself rebuilds nothing: no graph yet
        for _ in 0..<5 {
            rig.inputs.last?.reconfigure()
            mic.reconcileNow()
        }
        #expect(rig.inputs.count == 3)
        await mic.stopCapture()
        for await _ in stream {}
    }

    // MARK: Silent input

    @Test func silentCaptureRebuildsTheInputAndContinues() async throws {
        let rig = Rig(silenceTimeout: .milliseconds(20))
        let mic = rig.source()
        let reported = Mutex(false)
        mic.onNoInput = { reported.withLock { $0 = true } }
        let stream = try await mic.startCapture()
        let collected = Task { await Self.collect(stream) }
        try await Self.waitUntil { rig.inputs.count == 2 }
        #expect(rig.inputs[0].tornDown)
        #expect(rig.inputs[1].isRunning)
        rig.inputs[1].write(count: 800, value: 0.5)
        try await Self.waitUntil { rig.inputs[1].ring.totalWritten > 0 }
        try await Task.sleep(for: .milliseconds(60)) // past the second check: the new input has audio
        await mic.stopCapture()
        #expect(await collected.value.flatMap(\.samples).count == 800)
        #expect(!reported.withLock { $0 })
        #expect(rig.inputs.count == 2)
    }

    @Test func stillSilentAfterRebuildIsReportedOnce() async throws {
        let rig = Rig(silenceTimeout: .milliseconds(20))
        let mic = rig.source()
        let reports = Mutex(0)
        mic.onNoInput = { reports.withLock { $0 += 1 } }
        let stream = try await mic.startCapture()
        try await Self.waitUntil { reports.withLock { $0 } == 1 }
        try await Task.sleep(for: .milliseconds(60))
        #expect(reports.withLock { $0 } == 1)
        #expect(rig.inputs.count == 2) // one rebuild, no loop
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func captureWithAudioKeepsItsInput() async throws {
        let rig = Rig(silenceTimeout: .milliseconds(20))
        let mic = rig.source()
        let stream = try await mic.startCapture()
        rig.inputs[0].write(count: 160, value: 0.1)
        try await Task.sleep(for: .milliseconds(80))
        #expect(rig.inputs.count == 1)
        await mic.stopCapture()
        for await _ in stream {}
    }

    // MARK: Lid closed

    @Test func closedLidTakesAWiredInput() {
        let devices: [(device: AudioDeviceID, transport: UInt32?)] = [
            (85, kAudioDeviceTransportTypeBuiltIn), (120, kAudioDeviceTransportTypeBluetooth),
            (140, kAudioDeviceTransportTypeVirtual), (150, kAudioDeviceTransportTypeUSB),
        ]
        #expect(MicHAL.externalInput(among: devices) == 150)
    }

    @Test func closedLidWithoutAWiredInputKeepsTheMacsOwn() {
        // AirPods give no sound for a short phrase; virtual inputs, an iPhone nearby and unknown ones never count.
        let devices: [(device: AudioDeviceID, transport: UInt32?)] = [
            (85, kAudioDeviceTransportTypeBuiltIn), (120, kAudioDeviceTransportTypeBluetoothLE),
            (140, kAudioDeviceTransportTypeVirtual), (145, kAudioDeviceTransportTypeAggregate), (160, nil),
            (90, kAudioDeviceTransportTypeContinuityCaptureWired), (95, kAudioDeviceTransportTypeContinuityCaptureWireless),
        ]
        #expect(MicHAL.externalInput(among: devices) == nil)
    }

    // MARK: The user's order

    static let mac = MicInputInfo(device: 85, uid: "BuiltInMicrophoneDevice", name: "MacBook Air Microphone", builtIn: true)
    static let rode = MicInputInfo(device: 150, uid: "AppleUSBAudioEngine:RODE:NT-USB", name: "RODE NT-USB", builtIn: false)

    @Test func orderTakesTheFirstConnectedMicrophone() {
        let ranking = ["missing-display-mic", Self.rode.uid, Self.mac.uid]
        #expect(MicHAL.rankedInput(ranking, among: [Self.mac, Self.rode], lidClosed: false) == 150)
        #expect(MicHAL.rankedInput(ranking, among: [Self.mac], lidClosed: false) == 85)
    }

    @Test func orderSkipsTheMacsOwnWithTheLidClosed() {
        let ranking = [Self.mac.uid, Self.rode.uid]
        #expect(MicHAL.rankedInput(ranking, among: [Self.mac, Self.rode], lidClosed: true) == 150)
        #expect(MicHAL.rankedInput(ranking, among: [Self.mac], lidClosed: true) == nil) // → the default input
    }

    @Test func onlyMicrophonesThatHearAtOnceCanBeOrdered() {
        #expect(MicHAL.rankable(kAudioDeviceTransportTypeBuiltIn))
        #expect(MicHAL.rankable(kAudioDeviceTransportTypeUSB))
        #expect(MicHAL.rankable(kAudioDeviceTransportTypeDisplayPort))
        #expect(!MicHAL.rankable(kAudioDeviceTransportTypeBluetooth))
        #expect(!MicHAL.rankable(kAudioDeviceTransportTypeVirtual))
        #expect(!MicHAL.rankable(kAudioDeviceTransportTypeContinuityCaptureWired))
        #expect(!MicHAL.rankable(nil))
    }

    // MARK: Digital silence (only zeros)

    @Test func zerosAreReportedWithTheCauseAndSoundClearsIt() async throws {
        let rig = Rig()
        let mic = rig.source()
        let reports = Mutex<[MicSilenceCause?]>([])
        mic.onDigitalSilence = { cause in reports.withLock { $0.append(cause) } }
        let stream = try await mic.startCapture()
        rig.inputs[0].write(count: 8_000, value: 0) // 0.5 s of zeros
        try await Self.waitUntil { reports.withLock { $0.count } == 1 }
        rig.inputs[0].write(count: 4_000, value: 0)
        try await Task.sleep(for: .milliseconds(40))
        #expect(reports.withLock { $0 } == [.muted]) // once per change
        rig.inputs[0].write(count: 8_000, value: 0.01)
        try await Self.waitUntil { reports.withLock { $0.count } == 2 }
        #expect(reports.withLock { $0 } == [.muted, nil])
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func quietRoomIsNotSilence() async throws {
        let rig = Rig()
        let mic = rig.source()
        let reports = Mutex(0)
        mic.onDigitalSilence = { _ in reports.withLock { $0 += 1 } }
        let stream = try await mic.startCapture()
        rig.inputs[0].write(count: 16_000, value: 0.0001) // ≈ −80 dBFS: a silent room is still noise
        try await Task.sleep(for: .milliseconds(60))
        #expect(reports.withLock { $0 } == 0)
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func zerosAfterSoundAreANoiseSuppressorNotAProblem() async throws {
        let rig = Rig()
        let mic = rig.source()
        let reports = Mutex(0)
        mic.onDigitalSilence = { _ in reports.withLock { $0 += 1 } }
        let stream = try await mic.startCapture()
        rig.inputs[0].write(count: 1_600, value: 0.2) // a word…
        rig.inputs[0].write(count: 16_000, value: 0) // …then a pause the suppressor turns to exact zeros
        try await Task.sleep(for: .milliseconds(60))
        #expect(reports.withLock { $0 } == 0)
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func soundBeforeALateCheckStillCounts() async throws {
        let rig = Rig()
        let mic = rig.source()
        let reports = Mutex(0)
        mic.onDigitalSilence = { _ in reports.withLock { $0 += 1 } }
        let stream = try await mic.startCapture()
        // Sound, then more than a window of zeros between two checks: the sound is older than the newest window.
        rig.inputs[0].write(count: 800, value: 0.2)
        rig.inputs[0].write(count: 24_000, value: 0)
        try await Task.sleep(for: .milliseconds(60))
        #expect(reports.withLock { $0 } == 0)
        await mic.stopCapture()
        for await _ in stream {}
    }

    @Test func tooLittleAudioIsNotJudged() async throws {
        let rig = Rig()
        let mic = rig.source()
        let reports = Mutex(0)
        mic.onDigitalSilence = { _ in reports.withLock { $0 += 1 } }
        let stream = try await mic.startCapture()
        rig.inputs[0].write(count: 4_000, value: 0) // 0.25 s: shorter than the window
        try await Task.sleep(for: .milliseconds(60))
        #expect(reports.withLock { $0 } == 0)
        await mic.stopCapture()
        for await _ in stream {}
    }

    /// Polls `condition` (every 5 ms, up to 5 s) instead of asserting on wall-clock timing.
    static func waitUntil(_ condition: () -> Bool) async throws {
        for _ in 0..<1_000 where !condition() { try await Task.sleep(for: .milliseconds(5)) }
        #expect(condition())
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
    private var _streamRate: Double?
    let debounce: Duration
    let silenceTimeout: Duration

    init(debounce: Duration = .seconds(60), silenceTimeout: Duration = .seconds(60)) {
        self.debounce = debounce
        self.silenceTimeout = silenceTimeout
    }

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
    /// The rate the device's stream delivers now (nil: unknown, never a format change).
    var streamRate: Double? {
        get { lock.withLock { _streamRate } }
        set { lock.withLock { _streamRate = newValue } }
    }

    func source() -> MicSource {
        var hardware = MicHardware(
            makeInput: { [self] context in
                let input = FakeInput(context: context, sampleRate: rate, rig: self)
                lock.withLock { _inputs.append(input) }
                return input
            },
            // The built-in microphone instead of a Bluetooth default, like `MicHAL.currentSignature(preferBuiltIn:)`.
            currentDevice: { [self] preferBuiltIn, _ in
                preferBuiltIn && device?.bluetooth == true ? MicDeviceTests.builtIn : device
            },
            watchDefaultInput: { _ in nil },
            debounce: debounce,
            silenceTimeout: silenceTimeout)
        hardware.zeroCheckInterval = .milliseconds(5)
        hardware.silenceCause = { _ in .muted }
        hardware.streamRate = { [self] _ in streamRate }
        hardware.kind = { _ in "builtin" }
        return MicSource(preRollSeconds: 0, pollInterval: .milliseconds(2), hardware: hardware)
    }
}

private final class FakeInput: MicInput, @unchecked Sendable {
    let ring: AudioRingBuffer
    let sampleRate: Double
    let context: MicInputContext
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

    func stop() { isRunning = false }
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
