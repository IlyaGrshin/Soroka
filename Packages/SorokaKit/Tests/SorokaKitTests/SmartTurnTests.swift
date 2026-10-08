import CoreAI
import Foundation
import Testing
import SorokaAudio
import SorokaInference
import SorokaMetrics
import SorokaPipelines
import Synchronization

/// Always returns the same P(complete); counts calls.
final class FixedTurnDetector: TurnDetector, Sendable {
    let probability: Float
    private let count = Mutex(0)
    var calls: Int { count.withLock { $0 } }

    init(_ probability: Float) { self.probability = probability }

    func completionProbability(_ samples: [Float]) async throws -> Float {
        count.withLock { $0 += 1 }
        return probability
    }
}

@Suite struct TurnDetectionPipelineTests {
    /// Three 1.5 s tone bursts separated by `pause` seconds of near-silence, then 1 s of silence.
    static func audio(pause: Double) -> [Float] {
        var out = [Float](repeating: 0.001, count: 8_000)
        for burst in 0..<3 {
            out += (0..<24_000).map { Float(sin(Double($0) * 0.3)) * 0.3 }
            out += [Float](repeating: 0.001, count: burst == 2 ? 16_000 : Int(pause * 16_000))
        }
        return out
    }

    /// Replays the audio, releases the key after it and returns the segments.
    static func run(_ audio: [Float], detector: (any TurnDetector)?, configure: (inout DictationOptions) -> Void)
        async throws -> [DictationSegment] {
        var options = DictationOptions()
        options.removeFillers = false
        options.minSegment = 0.5
        configure(&options)
        let pipeline = DictationPipeline(engine: FakeEngine(), source: ScriptedAudioSource(samples: audio),
                                         turnDetector: detector, options: options)
        let stream = try await pipeline.begin(trace: TraceContext())
        let collector = Task { () -> [DictationSegment] in
            var got: [DictationSegment] = []
            for await event in stream { if case .segment(let s) = event { got.append(s) } }
            return got
        }
        _ = try await pipeline.end(trace: TraceContext())
        return await collector.value
    }

    @Test func offByDefaultKeepsFixedPause() async throws {
        // 0.3 s pauses are shorter than minPause (0.35 s): without the detector nothing is cut while held.
        let detector = FixedTurnDetector(0.99)
        let segments = try await Self.run(Self.audio(pause: 0.3), detector: detector) { _ in }
        #expect(detector.calls == 0)
        #expect(segments.filter { !$0.atRelease }.count == 1)  // only the last burst (1 s of trailing silence)
        #expect(segments.allSatisfy { !$0.turnCommit })
    }

    @Test func completeTurnCommitsBeforeMinPause() async throws {
        let detector = FixedTurnDetector(0.95)
        let segments = try await Self.run(Self.audio(pause: 0.3), detector: detector) {
            $0.turnDetection = true
            $0.turnThreshold = 0.7
        }
        #expect(detector.calls >= 3)
        #expect(segments.count == 3)
        #expect(segments.filter { $0.turnCommit }.count == 3)
        #expect(segments.allSatisfy { !$0.atRelease })
    }

    /// Dictation starts without Smart Turn (its first preparation takes about a minute) and gets it attached later.
    @Test func detectorAttachedLaterIsUsedFromTheNextDictation() async throws {
        var options = DictationOptions()
        options.removeFillers = false
        options.minSegment = 0.5
        options.turnDetection = true
        let audio = Self.audio(pause: 0.3)
        let source = ScriptedAudioSource(samples: audio)
        let pipeline = DictationPipeline(engine: FakeEngine(), source: source, options: options)
        #expect(await !pipeline.hasTurnDetector)
        func dictate() async throws -> [DictationSegment] {
            let stream = try await pipeline.begin(trace: TraceContext())
            let collector = Task { () -> [DictationSegment] in
                var got: [DictationSegment] = []
                for await event in stream { if case .segment(let s) = event { got.append(s) } }
                return got
            }
            _ = try await pipeline.end(trace: TraceContext())
            return await collector.value
        }
        // Without a detector the setting does nothing: the short pauses are not cut.
        let before = try await dictate()
        #expect(before.allSatisfy { !$0.turnCommit })
        let detector = FixedTurnDetector(0.95)
        await pipeline.setTurnDetector(detector)
        #expect(await pipeline.hasTurnDetector)
        let after = try await dictate()
        #expect(detector.calls >= 3)
        #expect(after.filter(\.turnCommit).count == 3)
    }

    @Test func incompleteTurnWaitsForLongerPause() async throws {
        // 0.5 s pauses would be cut by minPause; "incomplete" stretches the cut pause to 0.8 s.
        let detector = FixedTurnDetector(0.1)
        let segments = try await Self.run(Self.audio(pause: 0.5), detector: detector) {
            $0.turnDetection = true
            $0.incompletePause = 0.8
        }
        #expect(segments.count == 1)
        #expect(segments.first?.range.lowerBound == 0)
        let baseline = try await Self.run(Self.audio(pause: 0.5), detector: nil) { _ in }
        #expect(baseline.count == 3)
    }
}

/// Swift front end + Core AI asset vs the ONNX reference (fixtures from `Tools/convert/smart_turn/dump_fixtures.py`).
/// Enabled with SOROKA_SMART_TURN_DIR=<dir with smart_turn_v3_2_fp16.aimodel, mel_filters.f32, fixtures/>.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["SOROKA_SMART_TURN_DIR"] != nil))
struct SmartTurnParityTests {
    @available(macOS 27, *)
    @Test func matchesReference() async throws {
        let dir = URL(filePath: ProcessInfo.processInfo.environment["SOROKA_SMART_TURN_DIR"]!)
        let fixtures = dir.appending(path: "fixtures")
        let expected = try JSONDecoder().decode([String: Float].self, from: Data(contentsOf: fixtures.appending(path: "fixtures.json")))
        for unit in [ComputeUnit.neuralEngine, .cpu] {
            let detector = try await SmartTurnDetector(modelURL: dir.appending(path: "smart_turn_v3_2_fp16.aimodel"), computeUnit: unit)
            var worstFeature: Float = 0, worstProbability: Float = 0
            for (name, reference) in expected.sorted(by: { $0.key < $1.key }) {
                let audio = try readFloats(fixtures.appending(path: "\(name).audio.f32"))
                let referenceFeatures = try readFloats(fixtures.appending(path: "\(name).features.f32"))
                let features = detector.features(audio)
                #expect(features.count == referenceFeatures.count)
                worstFeature = max(worstFeature, zip(features, referenceFeatures).map { abs($0 - $1) }.max() ?? 0)
                let p = try await detector.completionProbability(audio)
                worstProbability = max(worstProbability, abs(p - reference))
                #expect((p >= 0.5) == (reference >= 0.5), "\(name): \(p) vs \(reference)")
            }
            print("smart turn \(unit): max |Δfeature| \(worstFeature), max |Δp| \(worstProbability)")
            #expect(worstFeature < 1e-3)
            #expect(worstProbability < 0.05)
        }
    }

    private func readFloats(_ url: URL) throws -> [Float] {
        try Data(contentsOf: url).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}
