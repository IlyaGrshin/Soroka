import Accelerate
import Foundation

/// Slow AGC for the VAD input only (recognition always gets the original audio). Silero VAD barely fires on
/// speech far below normal level (Golos crowd peaks at −50 dBFS); this lifts the loudest recent frames towards
/// `targetDB` with a fast attack and a slow release, so the gain is steady within a phrase.
///
/// Noise-floor guard: a running minimum of frame levels (rising slowly) tracks the background, and the gain never
/// lifts it above `floorCeilingDB` — pure noise or room tone is not amplified into something speech-like, and
/// a recording whose loudest part barely exceeds its background (no speech) gets little gain.
/// Frames are processed in order; one instance per stream.
public struct VADInputNormalizer: Sendable {
    /// Level (dBFS, frame RMS) the loudest recent frames are lifted to.
    public var targetDB: Float = -20
    /// Gain cap, dB. Loud input is never attenuated.
    public var maxGainDB: Float = 40
    /// The tracked background must stay below this after gain, dBFS.
    public var floorCeilingDB: Float = -45
    /// How fast the tracked speech level falls after the loudest frame, dB per second.
    public var releaseDBPerSecond: Float = 3
    /// How fast the tracked background rises when the input gets louder, dB per second.
    public var floorRiseDBPerSecond: Float = 2

    private var level: Float = -.infinity
    private var floor: Float = .infinity
    public private(set) var gainDB: Float = 0

    public init() {}

    public mutating func reset() {
        level = -.infinity
        floor = .infinity
        gainDB = 0
    }

    /// Returns the frame scaled for the VAD (16 kHz samples).
    public mutating func process(_ frame: [Float]) -> [Float] {
        guard !frame.isEmpty else { return frame }
        let gain = update(frame)
        return gain == 1 ? frame : vDSP.multiply(gain, frame)
    }

    /// Updates the trackers with the frame and returns the linear gain to apply to it.
    public mutating func update(_ frame: [Float]) -> Float {
        let seconds = Float(frame.count) / Float(AudioFormat.sampleRate)
        let db = 10 * log10(vDSP.meanSquare(frame) + 1e-12)
        guard db > -119 else { return 1 } // digital silence (e.g. a muted tap) says nothing about the background
        if db < floor { floor = db } else { floor = min(db, floor + floorRiseDBPerSecond * seconds) }
        level = db > level ? db : max(floor, level - releaseDBPerSecond * seconds)
        gainDB = max(0, min(maxGainDB, targetDB - level, floorCeilingDB - floor))
        return gainDB > 0.01 ? pow(10, gainDB / 20) : 1
    }

    /// Whole-recording variant (post-call pass): the same causal AGC run over the audio in `frame`-sample steps.
    public static func normalized(_ audio: [Float], frame: Int = 512) -> [Float] {
        var normalizer = VADInputNormalizer()
        var out = [Float]()
        out.reserveCapacity(audio.count)
        var i = 0
        while i < audio.count {
            out += normalizer.process(Array(audio[i..<min(i + frame, audio.count)]))
            i += frame
        }
        return out
    }
}
