@preconcurrency import AVFoundation
import Foundation
import Speech
import SorokaAudio
import SorokaCore
import SorokaMetrics

/// Apple's on-device speech models (macOS 26+). Zero app size: the models are system assets.
/// Before macOS 26 the Speech framework has no SpeechTranscriber / DictationTranscriber: every `isSupported` is false,
/// `prepare` and `transcribe` throw `unsupported`, so callers take their no-system-recognizer path.
/// `.transcription` = SpeechTranscriber (no Russian on macOS 27); `.dictation` = DictationTranscriber
/// (supports ru-RU on macOS 27, punctuation, far-field / short-form hints). `isSupported(_:)` checks at runtime.
public final class SpeechTranscriberEngine: ASREngine, @unchecked Sendable {
    public enum Kind: String, Sendable { case transcription, dictation }

    public let descriptor: EngineDescriptor
    public let language: Language
    public let kind: Kind
    private var format: AVAudioFormat?

    public init(language: Language = .en, kind: Kind = .transcription) {
        self.language = language
        self.kind = kind
        descriptor = EngineDescriptor(id: kind == .dictation ? "apple_dictation_transcriber" : "apple_speech_transcriber",
                                      languages: [language], backend: .system, quantization: "system", sizeBytes: 0,
                                      streaming: true)
    }

    public func isSupported() async -> Bool {
        guard #available(macOS 26, *) else { return false }
        let wanted = Locale(identifier: language.localeIdentifier).identifier(.bcp47)
        let locales = kind == .dictation ? await DictationTranscriber.supportedLocales : await SpeechTranscriber.supportedLocales
        return locales.contains { $0.identifier(.bcp47) == wanted }
    }

    public static func isSupported(_ language: Language) async -> Bool {
        guard #available(macOS 26, *) else { return false }
        let wanted = Locale(identifier: language.localeIdentifier)
        return await SpeechTranscriber.supportedLocales.contains { $0.identifier(.bcp47) == wanted.identifier(.bcp47) }
    }

    public static func isInstalled(_ language: Language) async -> Bool {
        guard #available(macOS 26, *) else { return false }
        let wanted = Locale(identifier: language.localeIdentifier)
        return await SpeechTranscriber.installedLocales.contains { $0.identifier(.bcp47) == wanted.identifier(.bcp47) }
    }

    /// The system module plus its result stream (final results only, as text).
    @available(macOS 26, *)
    func makeModule() -> (module: any SpeechModule, finals: AsyncThrowingStream<String, Error>) {
        let locale = Locale(identifier: language.localeIdentifier)
        switch kind {
        case .transcription:
            let t = SpeechTranscriber(locale: locale, preset: .transcription)
            return (t, AsyncThrowingStream { c in
                Task { do { for try await r in t.results where r.isFinal { c.yield(String(r.text.characters)) }; c.finish() } catch { c.finish(throwing: error) } }
            })
        case .dictation:
            // = preset .longDictation. With the .shortForm hint (.phrase / .shortDictation) the whole text arrives as
            // one result with isFinal == false, so a finals-only collector sees nothing; the text is the same.
            // ru-RU gets casing but no punctuation with any preset or option (asset 3100.50009.81609, 2026-10-07);
            // en-US is punctuated.
            let t = DictationTranscriber(locale: locale, contentHints: [], transcriptionOptions: [.punctuation],
                                         reportingOptions: [], attributeOptions: [])
            return (t, AsyncThrowingStream { c in
                Task { do { for try await r in t.results where r.isFinal { c.yield(String(r.text.characters)) }; c.finish() } catch { c.finish(throwing: error) } }
            })
        }
    }

    public func prepare() async throws {
        guard #available(macOS 26, *), await isSupported() else {
            throw SorokaError.unsupported("\(descriptor.id) \(language)")
        }
        let transcriber = makeModule().module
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
        guard #available(macOS 26, *) else { throw SorokaError.unsupported("\(descriptor.id) \(self.language)") }
        let duration = AudioFormat.duration(ofSamples: samples.count)
        let (transcriber, finals) = makeModule()
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let buffer = try Self.buffer(samples, format: format)
        let start = Timestamp.now()
        try await analyzer.prepareToAnalyze(in: buffer.format)

        let collector = Task {
            var text = ""
            for try await piece in finals { text += piece }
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
