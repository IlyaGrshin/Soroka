@preconcurrency import AVFoundation
import Foundation
import Speech
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// Apple's on-device SpeechTranscriber (macOS 26+). Zero app size: the model is a system asset.
/// Russian is not supported by the system model; `isSupported(_:)` checks at runtime.
public final class SpeechTranscriberEngine: ASREngine, @unchecked Sendable {
    public let descriptor: EngineDescriptor
    public let language: Language
    private var format: AVAudioFormat?

    public init(language: Language = .en) {
        self.language = language
        descriptor = EngineDescriptor(id: "apple_speech_transcriber", languages: [language], backend: .system,
                                      quantization: "system", sizeBytes: 0, streaming: true)
    }

    public static func isSupported(_ language: Language) async -> Bool {
        let wanted = Locale(identifier: language.localeIdentifier)
        return await SpeechTranscriber.supportedLocales.contains { $0.identifier(.bcp47) == wanted.identifier(.bcp47) }
    }

    public static func isInstalled(_ language: Language) async -> Bool {
        let wanted = Locale(identifier: language.localeIdentifier)
        return await SpeechTranscriber.installedLocales.contains { $0.identifier(.bcp47) == wanted.identifier(.bcp47) }
    }

    func makeTranscriber() -> SpeechTranscriber {
        SpeechTranscriber(locale: Locale(identifier: language.localeIdentifier), preset: .transcription)
    }

    public func prepare() async throws {
        guard await Self.isSupported(language) else { throw SorokaError.unsupported("SpeechTranscriber \(language)") }
        let transcriber = makeTranscriber()
        // Installing the system asset is done by the OS (like any system language download).
        if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            try await request.downloadAndInstall()
        }
        format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
        let start = Timestamp.now()
        _ = try await transcribe([Float](repeating: 0, count: 16_000), language: language)
        PerfRecorder.shared.record(.modelWarmup, start.milliseconds(to: .now()))
    }

    public func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription {
        let duration = AudioFormat.duration(ofSamples: samples.count)
        let transcriber = makeTranscriber()
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let buffer = try Self.buffer(samples, format: format)
        let start = Timestamp.now()
        try await analyzer.prepareToAnalyze(in: buffer.format)

        let collector = Task {
            var text = ""
            for try await result in transcriber.results where result.isFinal {
                text += String(result.text.characters)
            }
            return text
        }
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        continuation.yield(AnalyzerInput(buffer: buffer))
        continuation.finish()
        _ = try await analyzer.analyzeSequence(stream)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        let text = try await collector.value.trimmingCharacters(in: .whitespacesAndNewlines)

        let elapsed = start.milliseconds(to: .now())
        PerfRecorder.shared.record("asr.segment_ms[\(descriptor.variantKey)]", elapsed)
        if elapsed > 0 { PerfRecorder.shared.record("asr.rtfx[\(descriptor.variantKey)]", duration * 1000 / elapsed) }
        return Transcription(text: text, language: self.language, audioDuration: duration)
    }

    /// 16 kHz Float32 samples → PCM buffer in the analyzer's preferred format.
    static func buffer(_ samples: [Float], format target: AVAudioFormat?) throws -> AVAudioPCMBuffer {
        guard let source = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: AudioFormat.sampleRate,
                                         channels: 1, interleaved: false),
              let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: AVAudioFrameCount(max(samples.count, 1))) else {
            throw SorokaError.audio("buffer allocation")
        }
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        guard let target, target != source else { return input }
        guard let converter = AVAudioConverter(from: source, to: target),
              let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: AVAudioFrameCount(
                Double(samples.count) * target.sampleRate / source.sampleRate) + 64) else {
            throw SorokaError.audio("cannot convert to \(target)")
        }
        var consumed = false
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            if consumed { status.pointee = .endOfStream; return nil }
            consumed = true
            status.pointee = .haveData
            return input
        }
        if let error { throw error }
        return output
    }
}
