import SorokaCore
import SorokaText

/// What one dictation does, read once per key press: the user's settings (Settings → Диктовка, Текст, Звук and the
/// hidden developer defaults) and the routed model's parameters. Everything a dictation decides from settings comes
/// from here: the pipeline's options, live insertion, turning the music down, the text recipe, the journal labels.
public struct DictationConfig: Sendable, Equatable {
    /// The routed language (English with only the EN pack): fillers, the turn text cue and voice commands follow it.
    public var language: Language = .ru
    public var turnDetection = false
    public var turnThreshold: Float = 0.7
    /// Text cue fused with Smart Turn (developer default; Tools/convert/smart_turn/RESULTS.md «Text cue»).
    public var turnTextCue = false
    /// Live text every ~0.3 s; nil: the routed model decides (default on).
    public var streamingPartials: Bool?
    /// Settings → Диктовка «Вставлять текст во время речи».
    public var liveInsertion = true
    /// Settings → Звук «Приглушать звук во время диктовки».
    public var duckOutput = true
    /// Settings → Текст «Автопунктуация», «Автопрописные», «Голосовые команды».
    public var punctuation = true
    public var capitalization = true
    public var voiceCommands = true
    /// The routed model's parameters (`Route.choice`): streaming partials and their hop.
    public var routeStreamingPartials: Bool?
    public var routePartialHop: Double?

    public init() {}

    public var options: DictationOptions {
        var options = DictationOptions()
        options.language = language
        options.turnDetection = turnDetection
        options.turnThreshold = turnThreshold
        // With the text cue, unfinished phrases wait 0.7 s.
        if turnTextCue {
            options.turnTextCue = true
            options.turnTextThreshold = turnThreshold
            options.incompletePause = 0.7
        }
        options.streamingPartials = streamingPartials ?? routeStreamingPartials ?? true
        if let routePartialHop { options.partialHop = routePartialHop }
        return options
    }

    /// Live insertion needs the streaming partials.
    public var insertsLive: Bool { liveInsertion && options.streamingPartials }

    /// The text recipe with the user's vocabulary: `keepCase`, words that keep their case whatever the style.
    public func recipe(replacements: ReplacementMap, keepCase: Set<String>, snippets: SnippetExpander) -> DictationTextRecipe {
        let options = options
        var style = TextStyle(punctuation: punctuation, capitalization: capitalization)
        style.keepCase = keepCase
        return DictationTextRecipe(fillers: { options.postProcess($0) }, fillerPhrases: options.removedFillerPhrases,
                                   replacements: replacements, style: style,
                                   commands: voiceCommands ? .for(language) : .none, snippets: snippets)
    }

    /// The developer journal's labels for these settings.
    public var labels: [String: String] {
        ["lang": language.rawValue, "streaming_partials": String(options.streamingPartials),
         "turn_detection": String(turnDetection), "live_insertion": String(liveInsertion)]
    }
}
