@preconcurrency import AVFoundation
import Foundation
import Synchronization
import Testing
@testable import SorokaAudio

@Suite struct CaptureDrainTests {
    @Test func ringReadIntoKeepsWholeFrames() {
        let ring = AudioRingBuffer(capacity: 64)
        let values = (0..<7).map(Float.init)
        values.withUnsafeBufferPointer { ring.write($0) }
        let buffer = UnsafeMutableBufferPointer<Float>.allocate(capacity: 16)
        defer { buffer.deallocate() }
        // 7 samples of 2-channel frames: 6 are read, the odd one waits for its partner.
        #expect(ring.read(into: buffer, multiple: 2) == 6)
        #expect(Array(buffer[0..<6]) == [0, 1, 2, 3, 4, 5])
        [Float(7)].withUnsafeBufferPointer { ring.write($0) }
        #expect(ring.read(into: buffer, multiple: 2) == 2)
        #expect(Array(buffer[0..<2]) == [6, 7])
        #expect(ring.read(into: buffer) == 0)
    }

    @Test func drainerDownmixesInterleavedChannels() throws {
        let ring = AudioRingBuffer(capacity: 1_024)
        let frames: [Float] = [1, 3, -2, 2, 0.5, 0.25] // L/R pairs
        frames.withUnsafeBufferPointer { ring.write($0) }
        let drainer = RingDrainer(ring: ring, resampler: try StreamingResampler(inputRate: 16_000), channels: 2)
        #expect(drainer.drain() == [2, 0, 0.375])
    }

    /// The reused converter buffers give exactly the samples of the previous implementation (fresh buffers per block).
    @Test func resamplerMatchesFreshBuffersPerBlock() throws {
        let input = (0..<48_000).map { Float(sin(Double($0) * 0.05)) * 0.5 }
        let reused = try StreamingResampler(inputRate: 48_000)
        let reference = try ReferenceResampler(inputRate: 48_000)
        var a: [Float] = [], b: [Float] = []
        var position = 0
        var block = 1
        while position < input.count {
            let end = min(position + [240, 7, 960, 4_800, 1][block % 5], input.count)
            let chunk = Array(input[position..<end])
            a += reused.process(chunk)
            b += reference.process(chunk)
            position = end
            block += 1
        }
        #expect(a.count == b.count)
        #expect(a == b)
    }

    /// Stop while the producer keeps writing: the final drain runs only after the poller's last one, so the stream is
    /// one contiguous, duplicate-free run of what was written, with everything written before `stop` in it.
    @Test(arguments: 0..<20) func stopDrainsAfterThePoller(round: Int) async throws {
        let ring = AudioRingBuffer(capacity: 1 << 16)
        let (stream, continuation) = AsyncStream<AudioChunk>.makeStream()
        let capture = RingCapture(drainer: RingDrainer(ring: ring, resampler: try StreamingResampler(inputRate: 16_000)),
                                  continuation: continuation)
        capture.start(pollInterval: .microseconds(200))
        let writer = Writer(ring: ring)
        let producer = Thread { writer.run() }
        producer.start()
        try await Task.sleep(for: .milliseconds(5 + round % 4))
        let writtenBeforeStop = writer.written
        #expect(await capture.stop())
        #expect(await capture.stop() == false) // idempotent
        writer.finish()
        var received: [Float] = []
        var expectedStart = 0
        for await chunk in stream {
            #expect(chunk.startSample == expectedStart)
            expectedStart += chunk.samples.count
            received += chunk.samples
        }
        #expect(received.count >= writtenBeforeStop)
        #expect(received == (0..<received.count).map(Float.init))
    }
}

/// Feeds increasing sample values into a ring from a plain thread (stand-in for the real-time IO thread).
private final class Writer: Sendable {
    let ring: AudioRingBuffer
    private let count = Atomic<Int>(0)
    private let done = Atomic<Bool>(false)

    init(ring: AudioRingBuffer) { self.ring = ring }

    var written: Int { count.load(ordering: .acquiring) }
    func finish() { done.store(true, ordering: .releasing) }

    func run() {
        var next = 0
        var block = [Float](repeating: 0, count: 37)
        while !done.load(ordering: .acquiring), next < 60_000 {
            for i in block.indices { block[i] = Float(next + i) }
            block.withUnsafeBufferPointer { ring.write($0) }
            next += block.count
            count.store(next, ordering: .releasing)
            usleep(50)
        }
    }
}

/// The resampler before buffer reuse: new converter buffers for every block.
private final class ReferenceResampler {
    private let converter: AVAudioConverter
    private let inputFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat

    init(inputRate: Double) throws {
        inputFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: inputRate, channels: 1, interleaved: false)!
        outputFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!
        converter = AVAudioConverter(from: inputFormat, to: outputFormat)!
        converter.sampleRateConverterQuality = .max
    }

    func process(_ samples: [Float]) -> [Float] {
        guard !samples.isEmpty,
              let input = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(samples.count)) else { return [] }
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        let capacity = AVAudioFrameCount(Double(samples.count) * 16_000 / inputFormat.sampleRate) + 64
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else { return [] }
        var provided = false
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            if provided {
                status.pointee = .noDataNow
                return nil
            }
            provided = true
            status.pointee = .haveData
            return input
        }
        return Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
    }
}
