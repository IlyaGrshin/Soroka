import Foundation
import Testing
@testable import SorokaInference

@Suite struct NemotronDiarizerTests {
    typealias Cache = NemotronDiarizer.SpeakerCache
    static let d = NemotronDiarizer.dModel, s = NemotronDiarizer.speakers

    /// Frame t of a fake sequence: every value = t (to track which frames end up where).
    static func frames(_ range: Range<Int>) -> [Float] { range.flatMap { [Float](repeating: Float($0), count: d) } }

    @Test func turnsThresholdAndBridge() {
        // speaker 0 on for 10 ms frames 2..<5 and 7..<9 (gap 20 ms); speaker 1 never above 0.5
        var probs = [[Float]](repeating: [Float](repeating: 0.1, count: 8), count: 12)
        for t in [2, 3, 4, 7, 8] { probs[t][0] = 0.9 }
        probs[5][1] = 0.5  // not > threshold
        let raw = NemotronDiarizer.turns(probs)
        #expect(raw.count == 2)
        #expect(abs(raw[0].start - 0.02) < 1e-9 && abs(raw[0].end - 0.05) < 1e-9)
        let bridged = NemotronDiarizer.turns(probs, bridge: 0.05)
        #expect(bridged.count == 1)
        #expect(abs(bridged[0].end - 0.09) < 1e-9 && bridged[0].speaker == 0)
    }

    /// Post-call bridge (route `speakers.offline`, 1.0 s): a 0.8 s pause of one speaker stays one turn, a pause with
    /// another speaker inside does not, and a 1.2 s pause still splits.
    @Test func exclusiveBridgeOfPostCallRoute() {
        func probs(_ spans: [(Int, Range<Int>)], frames: Int) -> [[Float]] {
            var p = [[Float]](repeating: [Float](repeating: 0.05, count: 8), count: frames)
            for (speaker, range) in spans { for t in range { p[t][speaker] = 0.9 } }
            return p
        }
        let pause = probs([(0, 0..<100), (0, 180..<300)], frames: 300)
        #expect(NemotronDiarizer.exclusiveTurns(pause, bridge: 0.5).count == 2)
        let one = NemotronDiarizer.exclusiveTurns(pause, bridge: 1.0)
        #expect(one.count == 1 && abs(one[0].end - 3.0) < 1e-9)
        #expect(NemotronDiarizer.exclusiveTurns(probs([(0, 0..<100), (0, 220..<300)], frames: 300), bridge: 1.0).count == 2)
        let other = probs([(0, 0..<100), (1, 120..<150), (0, 180..<300)], frames: 300)
        #expect(NemotronDiarizer.exclusiveTurns(other, bridge: 1.0).map(\.speaker) == [0, 1, 0])
    }

    @Test func fifoFillsThenPopsIntoCacheThenCompresses() {
        let config = NemotronDiarizer.Config.low
        var cache = Cache(config: config, silence: [Float](repeating: -1, count: Self.d))
        var next = 0
        for step in 0..<120 {
            let context = cache.cacheCount + cache.fifoCount
            let chunk = config.chunkLength
            let sequence = cache.cache + cache.fifo + Self.frames(next..<next + chunk + config.rightContext)
            let valid = context + chunk + config.rightContext
            // two speakers alternating every 50 encoder frames, confident
            var probs = [Float](repeating: 0.02, count: valid * Self.s)
            for t in 0..<valid { probs[t * Self.s + ((t / 50) % 2)] = 0.95 }
            cache.update(sequence: sequence, probs: probs, chunkFrames: chunk)
            next += chunk
            #expect(cache.fifoCount <= config.fifoLength, "step \(step)")
            #expect(cache.cacheCount <= config.cacheLength, "step \(step)")
        }
        #expect(cache.compressed)
        #expect(cache.cacheCount == config.cacheLength)
        // 6 silent speakers + 2 active ones each get their reserved silence slot
        let silenceSlots = (0..<cache.cacheCount).filter { cache.cache[$0 * Self.d] == -1 }.count
        #expect(silenceSlots == 8)
    }

    @Test func compressGroupsBySpeakerInTimeOrder() {
        let config = NemotronDiarizer.Config(cacheLength: 16, fifoLength: 4, chunkLength: 2, rightContext: 0, updatePeriod: 4)
        let cache = Cache(config: config, silence: [Float](repeating: -1, count: Self.d))
        let f = 24
        var probs = [Float](repeating: 0.01, count: f * Self.s)
        for t in 0..<f { probs[t * Self.s + (t < 12 ? 1 : 0)] = 0.9 }  // speaker 1 first, then speaker 0
        let (embeds, kept) = cache.compress(embeds: Self.frames(0..<f), probs: probs)
        #expect(embeds.count == 16 * Self.d && kept.count == 16 * Self.s)
        let order = (0..<16).map { embeds[$0 * Self.d] }
        // speaker-major: speaker 0's frames (t ≥ 12, ascending) + its silence slot, then speaker 1's (t < 12) + silence,
        // then one silence slot per remaining speaker
        let firstSilence = order.firstIndex(of: -1)!
        #expect(order[..<firstSilence].allSatisfy { $0 >= 12 })
        #expect(zip(order[..<firstSilence], order[..<firstSilence].dropFirst()).allSatisfy { $0 < $1 })
        #expect(order.filter { $0 == -1 }.count == 8)
        #expect(order.filter { $0 >= 0 && $0 < 12 }.count + order.filter { $0 >= 12 }.count == 8)
    }
}
