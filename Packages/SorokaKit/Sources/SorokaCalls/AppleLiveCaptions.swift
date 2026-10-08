@preconcurrency import AVFoundation
import Foundation
import Speech
import Synchronization
import SorokaAudio
import SorokaCore

/// Streaming captions with Apple's SpeechTranscriber (system model, 0 MB in the app): the fallback for English when the
/// Parakeet pack is not installed. Volatile results become the caption tail, final results are committed.
@available(macOS 26, *)
final class AppleCaptionStream: Sendable {
    private struct State {
        var committed = ""
        var volatile = ""
        var shownVolatile = ""
    }

    private final class Shared: Sendable {
        let state = Mutex(State())
    }

    private let analyzer: SpeechAnalyzer
    private let input: AsyncStream<AnalyzerInput>.Continuation
    private let converter: ChunkConverter
    private let results: Task<Void, Never>
    private let shared = Shared()

    init(language: Language) async throws {
        let transcriber = SpeechTranscriber(locale: Locale(identifier: language.localeIdentifier), transcriptionOptions: [],
                                            reportingOptions: [.volatileResults], attributeOptions: [])
        analyzer = SpeechAnalyzer(modules: [transcriber])
        let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
        converter = try ChunkConverter(target: format)
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        input = continuation
        let shared = shared
        results = Task {
            do {
                for try await result in transcriber.results {
                    let text = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                    shared.state.withLock { s in
                        if result.isFinal {
                            if !text.isEmpty { s.committed += " " + text }
                            s.volatile = ""
                        } else {
                            s.volatile = text.isEmpty ? "" : " " + text
                        }
                    }
                }
            } catch {
                captionsLog.error("apple captions: \(String(describing: error), privacy: .public)")
            }
        }
        try await analyzer.prepareToAnalyze(in: converter.target)
        try await analyzer.start(inputSequence: stream)
    }

    /// Feeds 16 kHz samples; returns new committed text and the current tail when either changed.
    func push(_ samples: [Float]) throws -> LiveCaptions.Update? {
        if let buffer = try converter.convert(samples) { input.yield(AnalyzerInput(buffer: buffer)) }
        return take()
    }

    func finish() async throws -> LiveCaptions.Update? {
        input.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        await results.value
        shared.state.withLock { $0.volatile = "" }
        return take(force: true)
    }

    private func take(force: Bool = false) -> LiveCaptions.Update? {
        shared.state.withLock { s in
            guard force || !s.committed.isEmpty || s.volatile != s.shownVolatile else { return nil }
            defer { s.committed = ""; s.shownVolatile = s.volatile }
            return LiveCaptions.Update(committed: s.committed, volatile: s.volatile, language: nil)
        }
    }
}

/// 16 kHz mono Float32 chunks → the analyzer's audio format (one converter for the whole stream).
final class ChunkConverter: @unchecked Sendable {
    let source: AVAudioFormat
    let target: AVAudioFormat
    private let converter: AVAudioConverter?

    init(target: AVAudioFormat?) throws {
        guard let source = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: AudioFormat.sampleRate, channels: 1,
                                         interleaved: false) else { throw SorokaError.audio("format") }
        self.source = source
        self.target = target ?? source
        converter = target.flatMap { $0 == source ? nil : AVAudioConverter(from: source, to: $0) }
        if target != nil, target != source, converter == nil { throw SorokaError.audio("cannot convert to \(String(describing: target))") }
    }

    func convert(_ samples: [Float]) throws -> AVAudioPCMBuffer? {
        guard !samples.isEmpty,
              let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: AVAudioFrameCount(samples.count)) else { return nil }
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        guard let converter else { return input }
        let capacity = AVAudioFrameCount(Double(samples.count) * target.sampleRate / source.sampleRate) + 64
        guard let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return nil }
        var consumed = false
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            if consumed { status.pointee = .noDataNow; return nil }
            consumed = true
            status.pointee = .haveData
            return input
        }
        if let error { throw error }
        return output.frameLength > 0 ? output : nil
    }
}
