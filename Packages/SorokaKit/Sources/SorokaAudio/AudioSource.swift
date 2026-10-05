import SorokaCore

/// Where pipeline audio comes from: the microphone in the app, a file in the bench.
/// Both deliver 16 kHz mono chunks so the pipeline code is identical.
public protocol AudioSource: AnyObject, Sendable {
    /// Starts (or un-pauses) delivery. Implementations may keep hardware warm between captures.
    func startCapture() async throws -> AsyncStream<AudioChunk>
    /// Stops delivery and flushes remaining audio into the stream before finishing it.
    func stopCapture() async
}

/// Replays a file as if it were a live microphone; `speed` > 1 replays faster than real time.
public final class FileAudioSource: AudioSource, @unchecked Sendable {
    public let samples: [Float]
    public let chunkMilliseconds: Int
    public let speed: Double
    private var task: Task<Void, Never>?

    public init(samples: [Float], chunkMilliseconds: Int = 10, speed: Double = 1) {
        self.samples = samples
        self.chunkMilliseconds = chunkMilliseconds
        self.speed = speed
    }

    public convenience init(url: URL, chunkMilliseconds: Int = 10, speed: Double = 1) throws {
        try self.init(samples: AudioFileLoader.load(url), chunkMilliseconds: chunkMilliseconds, speed: speed)
    }

    public func startCapture() async throws -> AsyncStream<AudioChunk> {
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        let samples = samples
        let chunk = chunkMilliseconds * AudioFormat.samplesPerMillisecond
        let interval = Duration.milliseconds(Double(chunkMilliseconds) / speed)
        task = Task {
            let clock = ContinuousClock()
            var deadline = clock.now
            var position = 0
            while position < samples.count, !Task.isCancelled {
                let end = min(position + chunk, samples.count)
                continuation.yield(AudioChunk(samples: Array(samples[position..<end]), startSample: position))
                position = end
                if speed.isFinite {
                    deadline += interval
                    try? await clock.sleep(until: deadline)
                }
            }
            continuation.finish()
        }
        return stream
    }

    public func stopCapture() async {
        task?.cancel()
        await task?.value
    }
}

import Foundation
