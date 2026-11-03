import Foundation
import SorokaCore
import SorokaPipelines
import SorokaRouter

extension DictationConfig {
    /// The user's settings now (`SettingsKey`, registered defaults) for a dictation in `language` on `route`.
    static func current(language: Language, route: Route?, defaults: UserDefaults = .standard) -> Self {
        var settings = Self()
        settings.language = language
        settings.turnDetection = defaults.bool(forKey: SettingsKey.turnDetection)
        settings.turnThreshold = defaults.float(forKey: SettingsKey.turnThreshold)
        // `defaults write com.grshn.soroka turnTextCue -bool YES`
        settings.turnTextCue = defaults.bool(forKey: SettingsKey.turnTextCue)
        // `defaults write com.grshn.soroka streamingPartials -bool NO` → 1 s partials.
        settings.streamingPartials = defaults.object(forKey: SettingsKey.streamingPartials) as? Bool
        settings.liveInsertion = defaults.bool(forKey: SettingsKey.liveInsertion)
        settings.duckOutput = defaults.bool(forKey: SettingsKey.duckOutput)
        settings.punctuation = defaults.bool(forKey: SettingsKey.punctuation)
        settings.capitalization = defaults.bool(forKey: SettingsKey.capitalization)
        settings.voiceCommands = defaults.bool(forKey: SettingsKey.voiceCommands)
        settings.routeStreamingPartials = route?.choice.bool("streamingPartials")
        settings.routePartialHop = route?.choice.double("partialHop")
        return settings
    }
}
