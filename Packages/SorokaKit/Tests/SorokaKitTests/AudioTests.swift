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
}
