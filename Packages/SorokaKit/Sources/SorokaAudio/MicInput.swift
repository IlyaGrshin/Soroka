@preconcurrency import AVFoundation
import AudioToolbox
import CoreAudio
import SorokaCore

/// One built microphone input: an IO unit bound to one device, writing mono Float32 at `sampleRate` into `ring` from
/// the real-time thread (lock-free, no allocation). `MicSource` owns it and calls everything under its control lock;
/// a device change throws the whole input away and builds a new one.
protocol MicInput: AnyObject {
    var ring: AudioRingBuffer { get }
    var sampleRate: Double { get }
    var isRunning: Bool { get }
    func start() throws
    /// Stops IO between captures (the input device stops, the microphone indicator goes off); the unit stays
    /// prepared for a quick next start.
    func stop()
    /// Stops IO for good and removes the listeners; the input is not used again.
    func teardown()
}

/// What the IO callback needs, shared with the real-time thread.
struct MicInputContext: Sendable {
    var ioBufferFrames: UInt32
    var firstBuffer: FirstBufferClock
    /// The unit itself reported a configuration change (device format, device gone); called off the real-time thread.
    var onReconfigure: @Sendable () -> Void
    /// Bind the unit to this device (nil: the system default).
    var device: AudioDeviceID?
}

/// Seconds of device-rate audio the ring keeps (pre-roll and a slow consumer).
private let ringSeconds = 30.0

// MARK: - AVAudioEngine

/// `AVAudioEngine` input node → `AVAudioSinkNode`, the input unit bound to the default input device itself: by
/// default AVAudioEngine on macOS runs a private aggregate of the default input *and output* devices, so every capture
/// also starts the output device and loses ~23 ms more speech at a cold start (measured 2026-10-07, plan.md).
final class EngineMicInput: MicInput {
    let engine = AVAudioEngine()
    let ring: AudioRingBuffer
    let sampleRate: Double
    private var observer: (any NSObjectProtocol)?

    init(_ context: MicInputContext) throws {
        let input = engine.inputNode
        let configure = { (unit: AudioUnit?) in
            guard let unit else { return }
            if var device = context.device {
                AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                     &device, UInt32(MemoryLayout<AudioDeviceID>.size))
            }
            var frames = context.ioBufferFrames
            AudioUnitSetProperty(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0,
                                 &frames, UInt32(MemoryLayout<UInt32>.size))
        }
        if #available(macOS 27, *) {
            input.withAudioUnit { configure($0) }
        } else {
            configure(input.audioUnit)
        }
        // The rate of the bound device's own stream: the input node still reports the format of the engine's default
        // aggregate (default input + output) it started on, 44.1 or 48 kHz while AirPods record at 24 kHz, and an
        // engine connected at the wrong rate starts but never delivers a buffer (2026-11-02, plan.md).
        let rate = context.device.flatMap(MicHAL.inputStreamRate) ?? input.outputFormat(forBus: 0).sampleRate
        guard rate > 0 else { throw SorokaError.audio("No microphone input (0 Hz)") }
        sampleRate = rate
        let ring = AudioRingBuffer(capacity: Int(rate * ringSeconds))
        self.ring = ring
        let firstBuffer = context.firstBuffer
        let sink = AVAudioSinkNode { timestamp, frameCount, audioBufferList in
            // Real-time thread: copy channel 0 into the ring (and note the first buffer's time), nothing else.
            firstBuffer.noteIfUnset(timestamp.pointee.mHostTime)
            let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: audioBufferList))
            guard let first = buffers.first, let data = first.mData else { return noErr }
            ring.write(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Float.self), count: Int(frameCount)))
            return noErr
        }
        engine.attach(sink)
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false)
        if #available(macOS 27, *) {
            try engine.connectNode(input, to: sink, format: format)
        } else {
            engine.connect(input, to: sink, format: format)
        }
        engine.prepare()
        // The engine stops itself on a configuration change (device rate/format, device gone) and posts this.
        let onReconfigure = context.onReconfigure
        observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine,
                                                          queue: nil) { _ in onReconfigure() }
    }

    var isRunning: Bool { engine.isRunning }

    func start() throws { try engine.start() }

    /// `stop()` then `prepare()`: only IO stops, the IO unit is initialized again right away. With the input pinned to
    /// the device, `stop()` alone and `pause()` start just as fast (`soroka-bench mic-start`, 2026-10-07).
    func stop() {
        engine.stop()
        engine.prepare()
    }

    func teardown() {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        engine.stop()
    }
}

// MARK: - AUHAL (Bluetooth headsets)

/// State the input callback reads on the real-time thread: preallocated, never resized.
private final class HALRenderContext: @unchecked Sendable {
    var unit: AudioUnit?
    let ring: AudioRingBuffer
    let firstBuffer: FirstBufferClock
    let capacity: UInt32
    let samples: UnsafeMutablePointer<Float>
    let list: UnsafeMutablePointer<AudioBufferList>

    init(ring: AudioRingBuffer, firstBuffer: FirstBufferClock, capacity: UInt32) {
        self.ring = ring
        self.firstBuffer = firstBuffer
        self.capacity = capacity
        samples = .allocate(capacity: Int(capacity))
        samples.initialize(repeating: 0, count: Int(capacity))
        list = .allocate(capacity: 1)
        list.initialize(to: AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
            mNumberChannels: 1, mDataByteSize: capacity * 4, mData: UnsafeMutableRawPointer(samples))))
    }

    deinit {
        list.deallocate()
        samples.deallocate()
    }
}

/// Real-time input callback: pull the frames into the preallocated buffer, copy them into the ring. No locks, no
/// allocation, no dispatch.
private let halInputCallback: AURenderCallback = { refCon, flags, timestamp, _, frames, _ in
    let context = Unmanaged<HALRenderContext>.fromOpaque(refCon).takeUnretainedValue()
    guard let unit = context.unit, frames <= context.capacity else { return kAudioUnitErr_TooManyFramesToProcess }
    context.list.pointee.mBuffers.mDataByteSize = frames * UInt32(MemoryLayout<Float>.size)
    context.list.pointee.mBuffers.mData = UnsafeMutableRawPointer(context.samples)
    let status = AudioUnitRender(unit, flags, timestamp, 1, frames, context.list)
    guard status == noErr else { return status }
    context.firstBuffer.noteIfUnset(timestamp.pointee.mHostTime)
    context.ring.write(UnsafeBufferPointer(start: context.samples, count: Int(frames)))
    return noErr
}

/// A Bluetooth headset's input: a `kAudioUnitSubType_HALOutput` unit with input IO only, bound to the device, client
/// format = the device's own rate (our resampler does 16 kHz). Not `AVAudioEngine`: each new engine on AirPods waits for
/// their profile to change (`SetBluetoothAudioFormatAndWait`, twice), and an engine built while another one holds the
/// call profile timed out on both, 3 s each, under the control lock: the first dictation got its audio after 6 s
/// (2026-11-03). The unit is initialized only while it runs: an initialized input may already hold the call profile.
/// The device changing rate (entering or leaving that profile) or going away is reported via `onReconfigure`.
final class HALMicInput: MicInput {
    let ring: AudioRingBuffer
    let sampleRate: Double
    private let unit: AudioUnit
    private let context: HALRenderContext
    private var initialized = false
    private var listeners: [HALPropertyListener] = []

    init(_ context: MicInputContext) throws {
        guard let device = context.device ?? MicHAL.defaultInputDevice() else { throw SorokaError.audio("No microphone input device") }
        var description = AudioComponentDescription(componentType: kAudioUnitType_Output, componentSubType: kAudioUnitSubType_HALOutput,
                                                     componentManufacturer: kAudioUnitManufacturer_Apple,
                                                     componentFlags: 0, componentFlagsMask: 0)
        guard let component = AudioComponentFindNext(nil, &description) else { throw SorokaError.audio("No AUHAL component") }
        var instance: AudioUnit?
        try Self.check(AudioComponentInstanceNew(component, &instance), "AudioComponentInstanceNew")
        guard let unit = instance else { throw SorokaError.audio("AUHAL instance is nil") }
        do {
            var on: UInt32 = 1, off: UInt32 = 0
            try Self.set(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &on)
            try Self.set(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &off)
            var current = device
            try Self.set(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &current)
            var frames = context.ioBufferFrames
            _ = Self.trySet(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &frames)
            let rate = MicHAL.inputStreamRate(device) ?? MicHAL.nominalSampleRate(device) ?? 0
            guard rate > 0 else { throw SorokaError.audio("Microphone reports 0 Hz") }
            // Mono Float32 non-interleaved at the device's rate (the unit takes channel 0 of a multi-channel device).
            var client = AudioStreamBasicDescription(
                mSampleRate: rate, mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved,
                mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 1, mBitsPerChannel: 32,
                mReserved: 0)
            try Self.set(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &client)
            var allocate: UInt32 = 0
            _ = Self.trySet(unit, kAudioUnitProperty_ShouldAllocateBuffer, kAudioUnitScope_Output, 1, &allocate)
            var maxFrames = UInt32(0)
            var size = UInt32(MemoryLayout<UInt32>.size)
            AudioUnitGetProperty(unit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, &size)
            // Callback buffer: the unit's slice limit, never less than 4096 frames (a device may deliver more than
            // the requested IO size).
            let capacity = max(maxFrames, 4_096, context.ioBufferFrames * 4)
            sampleRate = rate
            ring = AudioRingBuffer(capacity: Int(rate * ringSeconds))
            let render = HALRenderContext(ring: ring, firstBuffer: context.firstBuffer, capacity: capacity)
            render.unit = unit
            self.context = render
            self.unit = unit
            var callback = AURenderCallbackStruct(inputProc: halInputCallback,
                                                  inputProcRefCon: Unmanaged.passUnretained(render).toOpaque())
            try Self.set(unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &callback)
        } catch {
            AudioComponentInstanceDispose(unit)
            throw error
        }
        let onReconfigure = context.onReconfigure
        let queue = DispatchQueue(label: "com.grshn.soroka.mic.hal")
        listeners = [kAudioDevicePropertyNominalSampleRate, kAudioDevicePropertyDeviceIsAlive].compactMap {
            HALPropertyListener(object: device, selector: $0, queue: queue, handler: onReconfigure)
        }
    }

    var isRunning: Bool {
        var running = UInt32(0)
        var size = UInt32(MemoryLayout<UInt32>.size)
        return AudioUnitGetProperty(unit, kAudioOutputUnitProperty_IsRunning, kAudioUnitScope_Global, 0, &running, &size) == noErr
            && running != 0
    }

    func start() throws {
        if !initialized {
            try Self.check(AudioUnitInitialize(unit), "AudioUnitInitialize")
            initialized = true
        }
        try Self.check(AudioOutputUnitStart(unit), "AudioOutputUnitStart")
    }

    func stop() {
        AudioOutputUnitStop(unit)
        if initialized { AudioUnitUninitialize(unit) }
        initialized = false
    }

    func teardown() {
        listeners.forEach { $0.cancel() }
        listeners = []
        stop()
    }

    deinit {
        teardown()
        // After dispose no callback can run, so the render context may go.
        AudioComponentInstanceDispose(unit)
    }

    private static func check(_ status: OSStatus, _ what: String) throws {
        guard status == noErr else { throw SorokaError.audio("\(what) failed (\(status))") }
    }

    private static func set<T: BitwiseCopyable>(_ unit: AudioUnit, _ property: AudioUnitPropertyID,
                                                _ scope: AudioUnitScope, _ element: AudioUnitElement,
                                                _ value: inout T) throws {
        try check(trySet(unit, property, scope, element, &value), "AudioUnitSetProperty \(property)")
    }

    private static func trySet<T: BitwiseCopyable>(_ unit: AudioUnit, _ property: AudioUnitPropertyID,
                                                   _ scope: AudioUnitScope, _ element: AudioUnitElement,
                                                   _ value: inout T) -> OSStatus {
        AudioUnitSetProperty(unit, property, scope, element, &value, UInt32(MemoryLayout<T>.size))
    }
}
