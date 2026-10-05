/// All models in the app consume 16 kHz mono Float32 PCM.
public enum AudioFormat {
    public static let sampleRate: Double = 16_000
    public static let samplesPerMillisecond = 16

    public static func duration(ofSamples n: Int) -> Double { Double(n) / sampleRate }
    public static func samples(forSeconds s: Double) -> Int { Int(s * sampleRate) }
}

/// A chunk of 16 kHz mono audio and the host time of its first sample.
public struct AudioChunk: Sendable {
    public var samples: [Float]
    /// Index of the first sample since the source started.
    public var startSample: Int
    public var hostTime: UInt64?

    public init(samples: [Float], startSample: Int, hostTime: UInt64? = nil) {
        self.samples = samples
        self.startSample = startSample
        self.hostTime = hostTime
    }
}
