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
