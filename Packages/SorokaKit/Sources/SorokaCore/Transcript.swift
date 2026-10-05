/// A recognized word with timing relative to the start of the audio it came from.
public struct Word: Sendable, Codable, Hashable {
    public var text: String
    public var start: Double
    public var end: Double
    public var confidence: Float?

    public init(text: String, start: Double, end: Double, confidence: Float? = nil) {
        self.text = text
        self.start = start
        self.end = end
        self.confidence = confidence
    }
}

/// Output of one ASR pass over a span of audio.
public struct Transcription: Sendable, Codable, Hashable {
    public var text: String
    public var language: Language?
    public var words: [Word]
    /// Seconds of audio covered.
    public var audioDuration: Double

    public init(text: String, language: Language? = nil, words: [Word] = [], audioDuration: Double) {
        self.text = text
        self.language = language
        self.words = words
        self.audioDuration = audioDuration
    }

    public static func empty(duration: Double = 0) -> Transcription {
        Transcription(text: "", audioDuration: duration)
    }
}
