import SorokaCore

/// Which runtime executes a model. Core AI is the default; others exist for benchmarking/fallback.
public enum BackendKind: String, Sendable, Codable, CaseIterable, Hashable {
    case coreAI = "coreai"
    case coreML = "coreml"
    case mlx
    case system
}

/// Static facts about an engine variant, used by the router, bench and budget checks.
public struct EngineDescriptor: Sendable, Codable, Hashable {
    /// Stable identifier, e.g. `gigaam_v3_e2e_ctc`.
    public var id: String
    public var languages: Set<Language>
    public var backend: BackendKind
    /// `fp16`, `int8`, `int4`, … or `system`.
    public var quantization: String
    public var sizeBytes: Int64
    public var streaming: Bool

    public init(id: String, languages: Set<Language>, backend: BackendKind, quantization: String,
                sizeBytes: Int64, streaming: Bool) {
        self.id = id
        self.languages = languages
        self.backend = backend
        self.quantization = quantization
        self.sizeBytes = sizeBytes
        self.streaming = streaming
    }

    /// Key used in routing tables and bench results: `id@backend:quant`.
    public var variantKey: String { "\(id)@\(backend.rawValue):\(quantization)" }
}

/// Batch ASR over a complete utterance/segment.
public protocol ASREngine: Sendable {
    var descriptor: EngineDescriptor { get }
    /// Loads, specializes and runs a warm-up inference so the first real call has no setup cost.
    func prepare() async throws
    func transcribe(_ samples: [Float], language: Language?) async throws -> Transcription
}

extension ASREngine {
    /// Transcribes consecutive pieces of at most `length` samples (input longer than the engine's largest window).
    func transcribeChunks(_ samples: [Float], length: Int, language: Language?) async throws -> [Transcription] {
        var parts: [Transcription] = []
        var start = 0
        while start < samples.count {
            let end = min(start + length, samples.count)
            parts.append(try await transcribe(Array(samples[start..<end]), language: language))
            start = end
        }
        return parts
    }
}
