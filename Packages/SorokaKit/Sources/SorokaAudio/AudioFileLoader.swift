@preconcurrency import AVFoundation
import SorokaCore

/// Decodes any audio file AVFoundation can read into 16 kHz mono Float32.
public enum AudioFileLoader {
    public static func load(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let input = file.processingFormat
        guard let output = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: AudioFormat.sampleRate,
                                         channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: input, to: output) else {
            throw SorokaError.audio("Cannot create converter for \(url.lastPathComponent)")
        }
        let frames = AVAudioFrameCount(file.length)
        guard let source = AVAudioPCMBuffer(pcmFormat: input, frameCapacity: max(frames, 1)) else {
            throw SorokaError.audio("Cannot allocate buffer")
        }
        try file.read(into: source)

        let ratio = AudioFormat.sampleRate / input.sampleRate
        let capacity = AVAudioFrameCount(Double(frames) * ratio) + 1024
        guard let converted = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: capacity) else {
            throw SorokaError.audio("Cannot allocate output buffer")
        }
        var consumed = false
        var error: NSError?
        converter.convert(to: converted, error: &error) { _, status in
            if consumed {
                status.pointee = .endOfStream
                return nil
            }
            consumed = true
            status.pointee = .haveData
            return source
        }
        if let error { throw error }
        let n = Int(converted.frameLength)
        return Array(UnsafeBufferPointer(start: converted.floatChannelData![0], count: n))
    }
}
