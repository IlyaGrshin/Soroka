import Foundation

/// 16-bit PCM mono WAV (what `AudioFileLoader` and the Python bench scripts read).
public enum WAVWriter {
    public static func data(_ samples: [Float], sampleRate: Int = 16_000) -> Data {
        let dataBytes = samples.count * 2
        var out = Data(capacity: 44 + dataBytes)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
        out.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + dataBytes))
        out.append(contentsOf: Array("WAVE".utf8))
        out.append(contentsOf: Array("fmt ".utf8)); u32(16); u16(1); u16(1)
        u32(UInt32(sampleRate)); u32(UInt32(sampleRate * 2)); u16(2); u16(16)
        out.append(contentsOf: Array("data".utf8)); u32(UInt32(dataBytes))
        var pcm = [Int16](repeating: 0, count: samples.count)
        for i in samples.indices { pcm[i] = Int16(max(-1, min(1, samples[i])) * 32_767) }
        pcm.withUnsafeBytes { raw in
            if Int16(littleEndian: 1) == 1 { out.append(contentsOf: raw) }
            else { for v in pcm { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } } }
        }
        return out
    }

    public static func write(_ samples: [Float], to url: URL, sampleRate: Int = 16_000) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data(samples, sampleRate: sampleRate).write(to: url, options: .atomic)
    }
}
