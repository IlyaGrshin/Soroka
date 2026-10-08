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
    func stop(_ mode: MicSource.IdleMode)
    /// Stops IO for good and removes the listeners; the input is not used again.
    func teardown()
}

/// What the IO callback needs, shared with the real-time thread.
struct MicInputContext: Sendable {
    var ioBufferFrames: UInt32
    var firstBuffer: FirstBufferClock
    /// The unit itself reported a configuration change (device format, device gone); called off the real-time thread.
    var onReconfigure: @Sendable () -> Void
    /// Bind the unit to this device (nil: the backend's default).
    var device: AudioDeviceID?
}

/// Seconds of device-rate audio the ring keeps (pre-roll and a slow consumer).
private let ringSeconds = 30.0

// MARK: - AVAudioEngine

/// `AVAudioEngine` input node → `AVAudioSinkNode`. With `pinDevice` the input unit is bound to the default input
/// device itself: by default AVAudioEngine on macOS runs a private aggregate of the default input *and output*
/// devices, so every capture also starts the output device (measured 2026-10-07, plan.md).
final class EngineMicInput: MicInput {
    let engine = AVAudioEngine()
    let ring: AudioRingBuffer
    let sampleRate: Double
    private var observer: (any NSObjectProtocol)?

    init(_ context: MicInputContext, pinDevice: Bool) throws {
        let input = engine.inputNode
        let configure = { (unit: AudioUnit?) in
            guard let unit else { return }
            if pinDevice, var device = context.device {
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
        let rate = input.outputFormat(forBus: 0).sampleRate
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

    func stop(_ mode: MicSource.IdleMode) {
        switch mode {
        case .stop: engine.stop()
        case .stopPrepared:
            engine.stop()
            engine.prepare()
        case .pause: engine.pause()
        }
    }

    func teardown() {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        engine.stop()
    }
}

// MARK: - AUHAL (input only)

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

/// An `kAudioUnitSubType_HALOutput` unit with input IO only (output IO off: the output device is never started),
/// bound to one device, client format = the device's own rate (no rate change on the device, no converter in the
/// unit), our resampler does 16 kHz. Initialized once and kept initialized while idle (`.stopPrepared`, `.pause`);
/// `.stop` uninitializes it too. Device rate changes and the device going away are reported via `onReconfigure`.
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
            // The device side of the input element: its hardware rate. The client side gets the same rate, mono
            // Float32 non-interleaved (the unit takes channel 0 of a multi-channel device).
            var deviceFormat = AudioStreamBasicDescription()
            var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
            try Self.check(AudioUnitGetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1,
                                                &deviceFormat, &size), "device format")
            let rate = deviceFormat.mSampleRate > 0 ? deviceFormat.mSampleRate : (MicHAL.nominalSampleRate(device) ?? 0)
            guard rate > 0 else { throw SorokaError.audio("Microphone reports 0 Hz") }
            var client = AudioStreamBasicDescription(
                mSampleRate: rate, mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved,
                mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 1, mBitsPerChannel: 32,
                mReserved: 0)
            try Self.set(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &client)
            var allocate: UInt32 = 0
            _ = Self.trySet(unit, kAudioUnitProperty_ShouldAllocateBuffer, kAudioUnitScope_Output, 1, &allocate)
            var maxFrames = UInt32(0)
            size = UInt32(MemoryLayout<UInt32>.size)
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
            try Self.check(AudioUnitInitialize(unit), "AudioUnitInitialize")
            initialized = true
        } catch {
            AudioComponentInstanceDispose(unit)
            throw error
        }
        // The device changing rate (e.g. a headset entering its call profile) or going away invalidates the unit.
        let onReconfigure = context.onReconfigure
        listeners = [kAudioDevicePropertyNominalSampleRate, kAudioDevicePropertyDeviceIsAlive].compactMap {
            HALPropertyListener(object: device, selector: $0, handler: onReconfigure)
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

    func stop(_ mode: MicSource.IdleMode) {
        AudioOutputUnitStop(unit)
        if mode == .stop, initialized {
            AudioUnitUninitialize(unit)
            initialized = false
        }
    }

    func teardown() {
        listeners.forEach { $0.cancel() }
        listeners = []
        AudioOutputUnitStop(unit)
        if initialized { AudioUnitUninitialize(unit) }
        initialized = false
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
