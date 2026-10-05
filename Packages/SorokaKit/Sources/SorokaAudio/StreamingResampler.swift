@preconcurrency import AVFoundation
import SorokaCore

/// Stateful mono resampler from the device rate to 16 kHz, fed with arbitrary-sized blocks.
public final class StreamingResampler: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let inputFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat
    public let inputRate: Double
    public let outputRate: Double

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
        guard !samples.isEmpty,
              let input = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(samples.count)) else { return [] }
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        let capacity = AVAudioFrameCount(Double(samples.count) * outputRate / inputRate) + 64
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
