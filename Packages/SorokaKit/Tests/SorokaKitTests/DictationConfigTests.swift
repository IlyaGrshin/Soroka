import Testing
import SorokaCore
import SorokaPipelines
import SorokaText

@Suite struct DictationConfigTests {
    @Test func defaultsAreTheShippedOnes() {
        let options = DictationConfig().options
        #expect(options.language == .ru)
        #expect(options.streamingPartials)
        #expect(!options.turnDetection)
        #expect(!options.turnTextCue)
        #expect(DictationConfig().insertsLive)
    }

    @Test func streamingPartialsFollowTheUserThenTheRoute() {
        var settings = DictationConfig()
        settings.routeStreamingPartials = false
        #expect(!settings.options.streamingPartials)
        #expect(!settings.insertsLive) // live insertion needs the partials
        settings.streamingPartials = true
        #expect(settings.options.streamingPartials)
        settings.routePartialHop = 0.56
        #expect(settings.options.partialHop == 0.56)
    }

    @Test func textCueUsesTheTurnThresholdAndWaitsLongerForUnfinishedPhrases() {
        var settings = DictationConfig()
        settings.turnThreshold = 0.6
        #expect(settings.options.incompletePause == DictationOptions().incompletePause)
        settings.turnTextCue = true
        #expect(settings.options.turnTextCue)
        #expect(settings.options.turnTextThreshold == 0.6)
        #expect(settings.options.incompletePause == 0.7)
    }

    @Test func liveInsertionOff() {
        var settings = DictationConfig()
        settings.liveInsertion = false
        #expect(!settings.insertsLive)
    }

    @Test func recipeFollowsTheTextSettingsAndLanguage() {
        let snippets = SnippetExpander([.init(phrase: "моя почта", text: "me@example.com")])
        var settings = DictationConfig()
        let recipe = settings.recipe(replacements: ReplacementMap([String: String]()), keepCase: [], snippets: snippets)
        #expect(recipe.style == TextStyle(punctuation: true, capitalization: true))
        #expect(recipe.wholeText("пиши на моя почта новая строка спасибо").commands == 1)

        settings.voiceCommands = false
        settings.capitalization = false
        let plain = settings.recipe(replacements: ReplacementMap([String: String]()), keepCase: [], snippets: .none)
        #expect(plain.wholeText("новая строка спасибо").commands == 0)
        #expect(plain.style.dropsFinalPeriod)

        settings.language = .en
        settings.voiceCommands = true
        let english = settings.recipe(replacements: ReplacementMap([String: String]()), keepCase: [], snippets: .none)
        #expect(english.wholeText("thanks new line see you").commands == 1)
    }

    @Test func wholeTextAppliesReplacementsStyleCommandsAndSnippets() {
        let recipe = DictationTextRecipe(replacements: ReplacementMap(["гитхаб": "GitHub"]), style: .standard,
                                         commands: .russian,
                                         snippets: SnippetExpander([.init(phrase: "моя почта", text: "me@example.com")]))
        let whole = recipe.wholeText("пиши в гитхаб и на моя почта")
        #expect(whole.text.contains("GitHub"))
        #expect(whole.text.contains("me@example.com"))
        #expect(whole.snippets == 1)
    }

    @Test func labelsNameTheLanguageAndTheResolvedPartials() {
        var settings = DictationConfig()
        settings.language = .en
        settings.routeStreamingPartials = false
        #expect(settings.labels["lang"] == "en")
        #expect(settings.labels["streaming_partials"] == "false")
    }
}
