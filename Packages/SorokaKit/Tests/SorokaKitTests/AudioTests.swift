import Foundation
import Testing
@testable import SorokaAudio

@Suite struct AudioTests {
    @Test func ringBufferWrapsAndKeepsLatest() {
        let ring = AudioRingBuffer(capacity: 8)
        let a: [Float] = [1, 2, 3, 4, 5, 6]
        a.withUnsafeBufferPointer { ring.write($0) }
        #expect(ring.readAvailable() == a)
        let b: [Float] = [7, 8, 9, 10, 11]
        b.withUnsafeBufferPointer { ring.write($0) }
        #expect(ring.latest(3) == [9, 10, 11])
        #expect(ring.readAvailable() == b)
        #expect(ring.readAvailable().isEmpty)
    }

    @Test func ringBufferOverrunKeepsNewest() {
        let ring = AudioRingBuffer(capacity: 4)
        let a: [Float] = Array(1...10).map(Float.init)
        a.withUnsafeBufferPointer { ring.write($0) }
        #expect(ring.readAvailable() == [7, 8, 9, 10])
    }

    @Test func energyVADSeparatesToneFromSilence() {
        let vad = EnergyVAD()
        let silence = [Float](repeating: 0.0005, count: 320)
        for _ in 0..<50 { _ = vad.energyProbability(silence) }
        let tone = (0..<320).map { Float(sin(Double($0) * 0.2)) * 0.3 }
        let p = vad.energyProbability(tone)
        let q = vad.energyProbability(silence)
        #expect(p > 0.9)
        #expect(q < 0.5)
    }

    @Test func vadNormalizerLiftsQuietSpeechButNotNoise() {
        func db(_ x: [Float]) -> Float { 10 * log10(x.reduce(0) { $0 + $1 * $1 } / Float(x.count) + 1e-12) }
        var seed: UInt64 = 1
        func noise(_ rms: Float) -> [Float] {
            (0..<512).map { _ in
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                return rms * 1.732 * (Float(seed >> 40) / Float(1 << 24) * 2 - 1)
            }
        }
        // Quiet talker: −60 dBFS tone bursts over a −95 dBFS floor → lifted to ≈ the target.
        var n = VADInputNormalizer()
        var last: [Float] = []
        for i in 0..<200 {
            let burst = i % 20 < 12
            let frame = burst ? (0..<512).map { 0.001 * 1.414 * sin(Float($0) * 0.2) } : noise(pow(10, -95 / 20))
            last = n.process(frame)
            if i == 191 { #expect(abs(db(last) - n.targetDB) < 3) }
        }
        // Pure noise at −60 dBFS: the background never ends up above the ceiling.
        var m = VADInputNormalizer()
        for _ in 0..<300 { last = m.process(noise(0.001)) }
        #expect(db(last) <= m.floorCeilingDB + 1)
        // Loud input is never attenuated; digital silence passes through.
        var l = VADInputNormalizer()
        let loud = noise(0.3)
        #expect(l.process(loud) == loud)
        #expect(l.process([Float](repeating: 0, count: 512)).allSatisfy { $0 == 0 })
    }
}
