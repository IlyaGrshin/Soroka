/// How one dictation's recognized text becomes the text that goes into the field: filler removal, the user's
/// replacements, punctuation and capitalization style, voice commands and snippets. Built once per key press; the live
/// insertion cursor applies it word by word as the text goes in.
public struct DictationTextRecipe: Sendable {
    /// Removes fillers ("эээ") from recognized text (`DictationOptions.postProcess`).
    public var fillers: @Sendable (String) -> String
    /// Discourse fillers that are removed (held back while they end the hypothesis).
    public var fillerPhrases: [String]
    public var replacements: ReplacementMap
    public var style: TextStyle
    public var commands: VoiceCommands
    public var snippets: SnippetExpander

    public init(fillers: @escaping @Sendable (String) -> String = { $0 }, fillerPhrases: [String] = [],
                replacements: ReplacementMap = ReplacementMap([String: String]()), style: TextStyle = .standard,
                commands: VoiceCommands = .none, snippets: SnippetExpander = .none) {
        self.fillers = fillers
        self.fillerPhrases = fillerPhrases
        self.replacements = replacements
        self.style = style
        self.commands = commands
        self.snippets = snippets
    }

    /// A live insertion cursor that applies this recipe.
    public func cursor(policy: LiveInsertionPolicy) -> LiveInsertionCursor {
        let replacements = replacements
        return LiveInsertionCursor(policy: policy, fillers: fillers, replacements: { replacements.apply($0) },
                                   replacementKeys: replacements.entries.map(\.from), fillerPhrases: fillerPhrases,
                                   style: style, commands: commands, snippets: snippets)
    }
}
