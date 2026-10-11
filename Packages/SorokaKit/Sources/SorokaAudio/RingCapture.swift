import Accelerate
import Synchronization

/// One capture's delivery from a real-time ring into an `AsyncStream` (microphone, process tap): a poller drains the
/// ring every `interval`; `stop` cancels the poller and waits for it before the final drain, then finishes the stream.
/// The ring and the resampler have a single consumer, so drains never overlap: each one runs under `source`, which
/// also lets a device change swap the ring mid-capture (`switchSource`) and end the stream without awaiting
/// (`finishNow`).
public final class RingCapture: Sendable {
    private struct State {
        var continuation: AsyncStream<AudioChunk>.Continuation
        var delivered = 0
        var poller: Task<Void, Never>?
        var stopping = false
        var onFirstDelivery: (@Sendable () -> Void)?
    }

    /// The ring being drained and whether the stream is finished. Lock order: `source`, then `state`.
    private struct Source {
        var drainer: RingDrainer
        var finished = false
    }

    private let source: Mutex<Source>
    private let state: Mutex<State>

    /// `preRoll` (16 kHz) goes into the stream first; `onFirstDelivery` runs once, when the first ring audio arrives.
    init(drainer: RingDrainer, continuation: AsyncStream<AudioChunk>.Continuation, preRoll: [Float] = [],
         onFirstDelivery: (@Sendable () -> Void)? = nil) {
        source = Mutex(Source(drainer: drainer))
        if !preRoll.isEmpty { continuation.yield(AudioChunk(samples: preRoll, startSample: 0)) }
        state = Mutex(State(continuation: continuation, delivered: preRoll.count, onFirstDelivery: onFirstDelivery))
    }

    /// A capture of `ring` (device rate, `channels` interleaved) delivered as 16 kHz mono into a new stream.
    public static func make(ring: AudioRingBuffer, resampler: StreamingResampler, channels: Int = 1,
                            pollInterval: Duration) -> (RingCapture, AsyncStream<AudioChunk>) {
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        let capture = RingCapture(drainer: RingDrainer(ring: ring, resampler: resampler, channels: channels),
                                  continuation: continuation)
        capture.start(pollInterval: pollInterval)
        return (capture, stream)
    }

    func start(pollInterval: Duration) {
        let poller = Task.detached(priority: .userInitiated) { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: pollInterval)
                self?.drainOnce()
            }
        }
        state.withLock { $0.poller = poller }
    }

    /// Delivers what is left and finishes the stream. Returns false if another `stop` already did (or is doing) it.
    @discardableResult
    public func stop() async -> Bool {
        guard let poller = beginStopping() else { return false }
        poller?.cancel()
        await poller?.value
        finish()
        return true
    }

    /// Ends the stream now, without waiting for the poller (a poll still running finds it finished): delivers what is
    /// left and finishes. Returns false if a `stop` already did (or is doing) it.
    @discardableResult
    func finishNow() -> Bool {
        guard let poller = beginStopping() else { return false }
        poller?.cancel()
        finish()
        return true
    }

    /// Marks the capture stopping and hands out its poller (`.some(nil)`: never started); nil if it already was.
    private func beginStopping() -> Task<Void, Never>?? {
        state.withLock { s -> Task<Void, Never>?? in
            guard !s.stopping else { return nil }
            s.stopping = true
            return .some(s.poller)
        }
    }

    /// A device change: delivers what is left in the current ring, then continues the same stream (sample positions
    /// keep counting) from `drainer`'s ring.
    func switchSource(to drainer: RingDrainer) {
        let first = source.withLock { s -> (@Sendable () -> Void)? in
            guard !s.finished else { return nil }
            let first = deliver(s.drainer.drain())
            s.drainer = drainer
            return first
        }
        first?()
    }

    private func drainOnce() {
        let first = source.withLock { s -> (@Sendable () -> Void)? in
            s.finished ? nil : deliver(s.drainer.drain())
        }
        first?()
    }

    private func finish() {
        let first = source.withLock { s -> (@Sendable () -> Void)? in
            guard !s.finished else { return nil }
            let first = deliver(s.drainer.drain())
            s.finished = true
            state.withLock { $0.continuation.finish() }
            return first
        }
        first?()
    }

    /// Yields `samples`; returns the one-time first-delivery callback to run outside the locks. Caller holds `source`.
    private func deliver(_ samples: [Float]) -> (@Sendable () -> Void)? {
        guard !samples.isEmpty else { return nil }
        return state.withLock { s -> (@Sendable () -> Void)? in
            s.continuation.yield(AudioChunk(samples: samples, startSample: s.delivered))
            s.delivered += samples.count
            defer { s.onFirstDelivery = nil }
            return s.onFirstDelivery
        }
    }
}

/// Consumer side of a capture ring: reads device-rate frames, downmixes interleaved channels (vDSP) and resamples to
/// 16 kHz. Scratch buffers are allocated once, so a drain allocates only the returned samples.
/// Single consumer: callers make sure two drains never overlap (the capture's poller, then the final drain at stop).
final class RingDrainer: @unchecked Sendable {
    let ring: AudioRingBuffer
    let resampler: StreamingResampler
    let channels: Int
    private let raw: UnsafeMutableBufferPointer<Float>
    private let mono: UnsafeMutableBufferPointer<Float>
    /// Frames read per block (~0.34 s at 48 kHz; a 5–20 ms poll reads a fraction of it).
    static let blockFrames = 16_384

    init(ring: AudioRingBuffer, resampler: StreamingResampler, channels: Int = 1) {
        self.ring = ring
        self.resampler = resampler
        self.channels = max(channels, 1)
        raw = .allocate(capacity: Self.blockFrames * self.channels)
        raw.initialize(repeating: 0)
        mono = .allocate(capacity: self.channels > 1 ? Self.blockFrames : 0)
        mono.initialize(repeating: 0)
    }

    deinit {
        raw.deallocate()
        mono.deallocate()
    }

    /// Everything unread, as 16 kHz mono (empty if nothing arrived).
    func drain() -> [Float] {
        var out: [Float] = []
        while true {
            let count = ring.read(into: raw, multiple: channels)
            guard count > 0 else { break }
            let frames = count / channels
            if channels == 1 {
                resampler.process(UnsafeBufferPointer(rebasing: raw[0..<count]), appendingTo: &out)
            } else {
                // Mean of the channels: sum in channel order, then scale (same values as a scalar loop for 2 channels).
                let n = vDSP_Length(frames)
                vDSP_vclr(mono.baseAddress!, 1, n)
                for c in 0..<channels {
                    vDSP_vadd(raw.baseAddress! + c, vDSP_Stride(channels), mono.baseAddress!, 1, mono.baseAddress!, 1, n)
                }
                var scale = 1 / Float(channels)
                vDSP_vsmul(mono.baseAddress!, 1, &scale, mono.baseAddress!, 1, n)
                resampler.process(UnsafeBufferPointer(rebasing: mono[0..<frames]), appendingTo: &out)
            }
            if count < raw.count { break } // ring emptied (a full block: more may be waiting)
        }
        return out
    }
}
