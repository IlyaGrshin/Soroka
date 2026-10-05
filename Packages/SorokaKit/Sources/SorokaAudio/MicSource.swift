@preconcurrency import AVFoundation
import AudioToolbox
import Synchronization
import SorokaCore
import SorokaMetrics

/// Always-warm microphone. The engine runs continuously into a lock-free ring buffer
/// (real-time thread, no allocation), so a capture starts instantly and includes `preRoll` of audio
/// recorded *before* the hotkey was pressed. Audio is only delivered while a capture is active.
public final class MicSource: AudioSource, @unchecked Sendable {
    public let preRollSeconds: Double
    public let pollInterval: Duration

    private let engine = AVAudioEngine()
    private var sink: AVAudioSinkNode?
    private var ring: AudioRingBuffer?
    private var resampler: StreamingResampler?
    private var deviceRate: Double = 48_000
    private let capture = Mutex<CaptureState?>(nil)

    private struct CaptureState {
        var continuation: AsyncStream<AudioChunk>.Continuation
        var task: Task<Void, Never>
        var delivered: Int
    }

    public init(preRollSeconds: Double = 0.3, pollInterval: Duration = .milliseconds(5)) {
        self.preRollSeconds = preRollSeconds
        self.pollInterval = pollInterval
    }

    public static func requestPermission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    /// Starts the engine (call once at app launch). Keeps the input hot so captures have ~0 startup cost.
    public func warmUp(ioBufferFrames: UInt32 = 256) throws {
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
        let sink = AVAudioSinkNode { _, frameCount, audioBufferList in
            // Real-time thread: copy channel 0 into the ring, nothing else.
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
        try engine.start()
    }

    public func shutdown() {
        engine.stop()
    }

    public func startCapture() async throws -> AsyncStream<AudioChunk> {
        if sink == nil { try warmUp() }
        guard let ring, let resampler else { throw SorokaError.audio("Microphone not started") }
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()

        let preRoll = ring.latest(Int(preRollSeconds * deviceRate))
        ring.skipToEnd()
        let first = resampler.process(preRoll)

        let pollInterval = pollInterval
        let task = Task.detached(priority: .userInitiated) { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: pollInterval)
                self?.drain(ring: ring, resampler: resampler)
            }
        }
        capture.withLock { $0 = CaptureState(continuation: continuation, task: task, delivered: 0) }
        if !first.isEmpty { deliver(first) }
        return stream
    }

    public func stopCapture() async {
        guard let state = capture.withLock({ $0 }) else { return }
        state.task.cancel()
        if let ring, let resampler { drain(ring: ring, resampler: resampler) }
        capture.withLock { $0 = nil }
        state.continuation.finish()
    }

    private func drain(ring: AudioRingBuffer, resampler: StreamingResampler) {
        let raw = ring.readAvailable()
        guard !raw.isEmpty else { return }
        let samples = resampler.process(raw)
        if !samples.isEmpty { deliver(samples) }
    }

    private func deliver(_ samples: [Float]) {
        capture.withLock { state in
            guard let s = state else { return }
            s.continuation.yield(AudioChunk(samples: samples, startSample: s.delivered))
            state?.delivered += samples.count
        }
    }
}
