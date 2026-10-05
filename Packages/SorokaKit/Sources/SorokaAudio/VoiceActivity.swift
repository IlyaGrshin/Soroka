import Accelerate

/// Frame-level speech/non-speech decisions used to cut audio at pauses.
/// Frames are fed strictly in order, one at a time (detectors may keep state across frames).
public protocol VoiceActivityDetector: Sendable {
    /// Frame size in samples at 16 kHz.
    var frameSize: Int { get }
    /// Speech probability for the next frame of `frameSize` samples.
    func speechProbability(_ frame: [Float]) async throws -> Float
    /// Clears state before a new capture.
    func reset() async
}

/// Adaptive-threshold energy VAD. Cheap baseline (and fallback) until Silero VAD is plugged in.
public final class EnergyVAD: VoiceActivityDetector, @unchecked Sendable {
    public let frameSize: Int
    private var noiseFloor: Float = 1e-4
    private let marginDB: Float

    public init(frameSize: Int = 320, marginDB: Float = 9) {
        self.frameSize = frameSize
        self.marginDB = marginDB
    }

    public func reset() async {}

    public func speechProbability(_ frame: [Float]) async throws -> Float {
        energyProbability(frame)
    }

    public func energyProbability(_ frame: [Float]) -> Float {
        let energy = vDSP.meanSquare(frame) + 1e-10
        let snrDB = 10 * log10(energy / noiseFloor)
        let probability = 1 / (1 + exp(-(snrDB - marginDB) / 2))
        // Noise floor: follows quieter frames immediately, rises on non-speech frames, and only creeps up during
        // speech (so a long loud phrase is not gradually reclassified as "noise" and cut in the middle).
        if energy < noiseFloor {
            noiseFloor = energy
        } else {
            let rate: Float = probability < 0.5 ? 0.02 : 0.0002
            noiseFloor = noiseFloor * (1 - rate) + energy * rate
        }
        return probability
    }
}

import Foundation

/// Finds cut points: positions after a pause of at least `minPause` following speech.
public struct PauseSegmenter: Sendable {
    public var minPauseSamples: Int
    public var minSegmentSamples: Int
    public var threshold: Float

    public init(minPause: Double = 0.3, minSegment: Double = 1.0, threshold: Float = 0.5) {
        minPauseSamples = Int(minPause * 16_000)
        minSegmentSamples = Int(minSegment * 16_000)
        self.threshold = threshold
    }
}
