@preconcurrency import AVFoundation
import SorokaCore

/// Stateful mono resampler from the device rate to 16 kHz, fed with arbitrary-sized blocks.
/// Not thread-safe (one consumer at a time); its converter buffers are reused and only grow, so the steady state of a
/// capture's drain loop allocates nothing but the returned samples.
public final class StreamingResampler: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let inputFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat
    public let inputRate: Double
    public let outputRate: Double
    private var input: AVAudioPCMBuffer?
    private var outputs: [AVAudioFrameCount: AVAudioPCMBuffer] = [:]

    public init(inputRate: Double, outputRate: Double = AudioFormat.sampleRate) throws {
        guard let input = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: inputRate, channels: 1, interleaved: false),
              let output = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: outputRate, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: input, to: output) else {
            throw SorokaError.audio("Cannot create resampler from \(inputRate) Hz")
        }
        converter.sampleRateConverterQuality = .max
        self.converter = converter
        self.inputFormat = input
        self.outputFormat = output
        self.inputRate = inputRate
        self.outputRate = outputRate
    }

    public func process(_ samples: [Float]) -> [Float] {
        if inputRate == outputRate { return samples }
        var out: [Float] = []
        samples.withUnsafeBufferPointer { process($0, appendingTo: &out) }
        return out
    }

    /// Resamples `samples` and appends the result to `out`.
    public func process(_ samples: UnsafeBufferPointer<Float>, appendingTo out: inout [Float]) {
        guard let source = samples.baseAddress, !samples.isEmpty else { return }
        if inputRate == outputRate {
            out.append(contentsOf: samples)
            return
        }
        let frames = AVAudioFrameCount(samples.count)
        // The converter emits as much as fits the output buffer, so its capacity must stay exactly this (a larger
        // reused buffer changes what is held back between blocks): reuse only same-capacity buffers.
        let capacity = AVAudioFrameCount(Double(samples.count) * outputRate / inputRate) + 64
        guard let input = buffer(&self.input, format: inputFormat, capacity: frames),
              let output = outputBuffer(capacity: capacity) else { return }
        input.frameLength = frames
        input.floatChannelData![0].update(from: source, count: samples.count)
        output.frameLength = 0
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
        out.append(contentsOf: UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
    }

    /// An output buffer of exactly `capacity` frames; a capture's polls see a handful of block sizes, so a few are kept.
    private func outputBuffer(capacity: AVAudioFrameCount) -> AVAudioPCMBuffer? {
        if let cached = outputs[capacity] { return cached }
        if outputs.count >= 8 { outputs.removeAll(keepingCapacity: true) }
        let buffer = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity)
        outputs[capacity] = buffer
        return buffer
    }

    /// The reusable buffer in `slot`, replaced by a larger one when it is smaller than `capacity`.
    private func buffer(_ slot: inout AVAudioPCMBuffer?, format: AVAudioFormat, capacity: AVAudioFrameCount) -> AVAudioPCMBuffer? {
        if let existing = slot, existing.frameCapacity >= capacity { return existing }
        slot = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: max(capacity, 1_024))
        return slot
    }
}
