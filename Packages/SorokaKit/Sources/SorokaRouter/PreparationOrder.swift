/// Which models are prepared for this Mac after a launch, a pack install or an OS update, and in what order.
/// The Neural Engine compiler works on one model at a time, so the order decides what the user waits for:
/// 1. the dictation recognizer (onboarding waits only for it; it serves from the CPU while the Neural Engine is prepared);
/// 2. end of phrase (Smart Turn), when enabled: it joins dictation once ready, dictation never waits for it;
/// 3. the other language's recognizer (captions, calls);
/// 4. live speaker labels (captions, calls).
public enum PreparationOrder {
    public struct Item: Sendable, Hashable {
        public var task: RouteTask
        public var language: RouteLanguage

        public init(_ task: RouteTask, _ language: RouteLanguage = .auto) {
            self.task = task
            self.language = language
        }
    }

    /// - Parameters:
    ///   - dictation: the dictation language (Russian when its pack is installed).
    ///   - languages: installed recognition languages.
    ///   - turnDetection: Settings → Диктовка → Smart Turn.
    public static func items(dictation: RouteLanguage, languages: Set<RouteLanguage>, turnDetection: Bool) -> [Item] {
        var items = [Item(.dictation, dictation)]
        if turnDetection { items.append(Item(.endOfTurn)) }
        // Captions in the dictation language reuse the dictation recognizer; the other language needs its own.
        for other in [RouteLanguage.ru, .en] where other != dictation && languages.contains(other) {
            items.append(Item(.captions, other))
        }
        items.append(Item(.speakersLive))
        return items
    }

    /// Items after the dictation recognizer: prepared in the background.
    public static func background(dictation: RouteLanguage, languages: Set<RouteLanguage>, turnDetection: Bool) -> [Item] {
        Array(items(dictation: dictation, languages: languages, turnDetection: turnDetection).dropFirst())
    }
}
