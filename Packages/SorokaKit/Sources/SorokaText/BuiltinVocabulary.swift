import Foundation

/// The built-in vocabulary for design and development (Settings → Словарь → «Словарь для дизайна и разработки»):
/// people who dictate in Russian say product names and abbreviations in Russian but write them in Latin
/// («в фигме» → «в Figma», «эс кью эль» → «SQL»), and use jargon written in Cyrillic (деплой, ревью, вайрфрейм).
///
/// - `entries`: replacements. Each Russian spelling is expanded into its case forms (`Inflection`) and every form maps
///   to the uninflected Latin name, as Russian IT texts write it («на гитхабе» → «на GitHub»). Words that are also
///   ordinary Russian words or common names are left out or only replaced after a preposition (`after`); examples:
///   «ява», «го», «скетч», «зум», «сафари», «курсор» are out, «кафка» and «питон» need a preposition.
/// - `terms`: Cyrillic jargon boosted in recognition (`GigaAMRNNTEngine.setBiasPhrases`), never replaced.
///
/// The user's own replacements and terms, and pairs learned from corrections, win over these (`Vocabulary`).
public enum BuiltinVocabulary {
    /// One written form and the Russian spellings that turn into it.
    public struct Entry: Sendable, Identifiable, Equatable {
        /// What is inserted: «Figma», «GitHub», «CI/CD».
        public let written: String
        /// Spellings in their base form («фигма»; shown in Settings).
        public let spoken: [String]
        /// Keys replaced anywhere: the case forms of the spellings, plus Latin spellings to fix the case of («github»).
        public let forms: [String]
        /// Keys replaced only right after one of the `after` words (`ReplacementMap.Rule.after`): «на питоне».
        public let guardedForms: [String]
        public let after: Set<String>
        /// No form is replaced right after these words (`ReplacementMap.Rule.notAfter`): «остров Котлин».
        public let notAfter: Set<String>
        /// Spellings for the recognizer's phrase list: the unguarded base forms of product names (not letter-by-letter
        /// abbreviations, not guarded ordinary words).
        public let boosted: [String]

        public var id: String { written }

        public var rules: [ReplacementMap.Rule] {
            forms.map { ReplacementMap.Rule(from: $0, to: written, notAfter: notAfter) }
                + guardedForms.map { ReplacementMap.Rule(from: $0, to: written, after: after, notAfter: notAfter) }
        }
    }

    /// Case forms of a Russian spelling. Multi-word spellings inflect their last word.
    public enum Inflection: Sendable {
        /// Feminine in -а: фигма, фигмы, фигме, фигму, фигмой (-и after г, к, х, ж, ш, ч, щ).
        case feminine
        /// Masculine ending in a consonant: докер, докера, докеру, докером, докере.
        case masculine
        /// Masculine in -й: протопай, протопая, протопаю, протопае (the instrumental is left out when it is a verb).
        case masculineJ
        /// Not inflected: миро, убунту, «эс кью эль».
        case none

        public func forms(of spelling: String) -> [String] {
            var words = spelling.split(separator: " ").map(String.init)
            guard let last = words.popLast() else { return [] }
            let prefix = words.isEmpty ? "" : words.joined(separator: " ") + " "
            let endings: [String]
            let stem: String
            switch self {
            case .none:
                return [spelling]
            case .feminine:
                stem = String(last.dropLast())
                let soft = "гкхжшчщ".contains(stem.last ?? " ")
                endings = ["а", soft ? "и" : "ы", "е", "у", "ой"]
            case .masculine:
                stem = last
                let sibilant = "жшчщц".contains(last.last ?? " ")
                endings = ["", "а", "у", sibilant ? "ем" : "ом", "е"]
            case .masculineJ:
                stem = String(last.dropLast())
                endings = ["й", "я", "ю", "е"]
            }
            return endings.map { prefix + stem + $0 }
        }
    }

    /// Builds an entry. A spelling is "spelling:kind" (`f` feminine, `m` masculine, `j` masculine in -й, none = not
    /// inflected) or "a|b|c" (exactly these forms, the first is the base). `guarded` spellings are replaced only right
    /// after one of the `after` words; `latin`: extra keys as written (case fixes).
    static func entry(_ written: String, _ spoken: [String], guarded: [String] = [], after: [String] = [],
                      notAfter: [String] = [], latin: [String] = [], boost: Bool = true) -> Entry {
        var seen = Set<String>()
        func expand(_ specs: [String]) -> (bases: [String], forms: [String]) {
            var bases: [String] = []
            var forms: [String] = []
            for spec in specs {
                if spec.contains("|") {
                    let explicit = spec.split(separator: "|").map(String.init)
                    bases.append(explicit[0])
                    forms += explicit
                    continue
                }
                let parts = spec.split(separator: ":").map(String.init)
                let kind: Inflection = switch parts.count > 1 ? parts[1] : "" {
                case "f": .feminine
                case "m": .masculine
                case "j": .masculineJ
                default: .none
                }
                bases.append(parts[0])
                forms += kind.forms(of: parts[0])
            }
            return (bases, forms.filter { seen.insert(ReplacementMap.key($0)).inserted })
        }
        let free = expand(spoken)
        let latinForms = latin.filter { seen.insert(ReplacementMap.key($0)).inserted }
        let guardedSpellings = expand(guarded)
        return Entry(written: written, spoken: free.bases + guardedSpellings.bases, forms: free.forms + latinForms,
                     guardedForms: guardedSpellings.forms, after: Set(after), notAfter: Set(notAfter),
                     boosted: boost ? free.bases.filter { !$0.contains(" ") && !CorrectionDiff.hasLatin($0) } : [])
    }

    // MARK: - Replacements

    /// Design tools.
    static let design: [Entry] = [
        entry("Figma", ["фигма:f"], latin: ["figma"]),
        entry("FigJam", ["фигджем:m", "фиджем:m"], latin: ["figjam", "fig jam"]),
        // «миро» is also chrism (church): only after a preposition.
        entry("Miro", [], guarded: ["миро"], after: ["в", "во", "на", "из"]),
        // Unstressed «о» sounds like «а»: «наушн».
        entry("Notion", ["ноушен:m", "ноушн:m", "наушен:m", "наушн:m"]),
        // «протопаем» (we'll stomp) is left out.
        entry("ProtoPie", ["протопай|протопая|протопаю|протопае"], latin: ["protopie"]),
        entry("Framer", ["фреймер:m"]),
        entry("Webflow", ["вебфлоу", "веб флоу"], latin: ["webflow"]),
        entry("Zeplin", ["зеплин:m"]),
        entry("Behance", ["беханс:m", "биханс:m"]),
        entry("Pinterest", ["пинтерест:m"]),
        entry("Storybook", ["сторибук:m"]),
        entry("Tailwind", ["тейлвинд:m", "тэйлвинд:m"], latin: ["tailwind"]),
        entry("Lottie", ["лотти"]),
        entry("After Effects", ["афтер эффектс", "афтерэффектс"], latin: ["after effects"], boost: false),
        entry("Adobe", ["адоби"]),
        entry("InVision", ["инвижн:m", "инвижен:m"], latin: ["invision"]),
        entry("Jira", ["джира:f"], latin: ["jira"]),
        entry("Confluence", ["конфлюенс:m", "конфлуенс:m"], latin: ["confluence"]),
        entry("Linear", ["линеар:m"]),
        entry("Trello", ["трелло", "трело"], latin: ["trello"]),
        entry("YouTrack", ["ютрек:m", "ютрэк:m"], latin: ["youtrack"]),
        entry("Slack", ["слак:m"]),
    ]

    /// Development: platforms, languages, frameworks, services.
    static let development: [Entry] = [
        entry("GitHub", ["гитхаб:m", "гит хаб:m"], latin: ["github"]),
        entry("GitHub Actions", ["гитхаб экшенс", "гитхаб экшнс"], latin: ["github actions"]),
        // «гитлаби»: how the model often spells «гитлабе».
        entry("GitLab", ["гитлаб:m", "гит лаб:m", "гитлаби"], latin: ["gitlab"]),
        entry("Bitbucket", ["битбакет:m", "битбаккет:m"], latin: ["bitbucket"]),
        // «гита» (the Gita) is left out.
        entry("Git", ["гит|гите|гиту|гитом"]),
        entry("Xcode", ["икскод:m", "икс код:m"], latin: ["xcode", "x code"]),
        // SWIFT payments are written in Latin too («по свифту» → «по Swift»: only the case differs).
        entry("Swift", ["свифт:m"]),
        entry("SwiftUI", ["свифт ю ай", "свифтюай"], latin: ["swiftui", "swift ui"], boost: false),
        // Also an island (Kronstadt): «остров Котлин» stays, «на Котлине» about the island does not.
        entry("Kotlin", ["котлин:m"], notAfter: ["остров", "острова", "острову", "островом", "острове"]),
        // «ява» (Java the island, the motorbike) is left out.
        entry("Java", ["джава:f"]),
        entry("JavaScript", ["джаваскрипт:m", "джава скрипт:m"], latin: ["javascript", "java script"]),
        entry("TypeScript", ["тайпскрипт:m", "тайп скрипт:m"], latin: ["typescript", "type script"]),
        // «питон» is a snake: only «на питоне» (writing in Python).
        entry("Python", ["пайтон:m"], guarded: ["питоне|питон"], after: ["на"]),
        // «го» is a word: only the «голанг» spelling.
        entry("Go", ["голанг:m"]),
        entry("React", ["реакт:m"]),
        entry("Angular", ["ангуляр:m"]),
        entry("Svelte", ["свелт:m"]),
        entry("Next.js", ["некст джи эс", "некстджиэс"], boost: false),
        entry("Node.js", ["нод джи эс", "ноджиэс", "нодджиэс"], latin: ["node js", "nodejs"], boost: false),
        entry("Django", ["джанго"]),
        entry("Laravel", ["ларавел:m"]),
        // Also a dockworker («работал докером»): the instrumental is left out.
        entry("Docker", ["докер|докера|докеру|докере"]),
        entry("Docker Compose", ["докер компоуз", "докер композ"]),
        entry("Kubernetes", ["кубернетес:m", "кубернетис:m"], latin: ["kubernetes"]),
        entry("Postgres", ["постгрес:m", "постгресс:m"]),
        entry("PostgreSQL", ["постгрес кью эль", "постгрескьюэль"], latin: ["postgresql", "postgre sql"], boost: false),
        entry("MySQL", ["май эс кью эль", "майэскьюэль"], latin: ["mysql", "my sql"], boost: false),
        // «редис» is a radish, «Кафка» a writer: only after «в»/«из» («в редисе», «в кафку»).
        entry("Redis", [], guarded: ["редисе|редис"], after: ["в", "во"]),
        entry("Kafka", [], guarded: ["кафке|кафку|кафки"], after: ["в", "во", "из"]),
        entry("ClickHouse", ["кликхаус:m"], latin: ["clickhouse", "click house"]),
        entry("MongoDB", ["монго", "монгодб"], latin: ["mongodb", "mongo db"]),
        entry("Elasticsearch", ["эластиксерч:m", "эластик серч:m"], latin: ["elasticsearch"]),
        entry("Grafana", ["графана:f"], latin: ["grafana"]),
        // Prometheus the god is «Прометей».
        entry("Prometheus", ["прометеус:m"]),
        entry("Sentry", ["сентри"]),
        entry("Terraform", ["терраформ:m", "тераформ:m", "тираформ:m"]),
        entry("Ansible", ["ансибл:m"]),
        entry("Jenkins", ["дженкинс:m"]),
        entry("Nginx", ["энджинкс:m", "нджинкс:m", "энжинкс:m"], latin: ["nginx"]),
        entry("Linux", ["линукс:m"]),
        entry("Ubuntu", ["убунту"]),
        entry("macOS", ["макос:m", "мак ос"], latin: ["macos", "mac os"]),
        entry("iOS", ["айос", "ай ос"], latin: ["ios"]),
        // «андроид» is also a robot: only «на андроиде», «под андроид», «для андроида».
        entry("Android", [], guarded: ["андроид:m"], after: ["на", "под", "для"]),
        entry("App Store", ["аппстор:m", "эпстор:m", "апп стор:m", "эп стор:m"], latin: ["appstore", "app store"]),
        entry("TestFlight", ["тестфлайт:m", "тест флайт:m"], latin: ["testflight"]),
        entry("VS Code", ["ви эс код:m", "вс код:m"], latin: ["vs code", "vscode"]),
        entry("IntelliJ", ["интеллидж", "интелидж"]),
        entry("webpack", ["вебпак:m"], latin: ["webpack"]),
        entry("Homebrew", ["хомбрю"]),
        entry("Copilot", ["копайлот:m", "копилот:m"]),
        entry("ChatGPT", ["чат джи пи ти", "чатджипити", "чат гпт", "чат gpt|чата gpt|чату gpt|чатом gpt|чате gpt"],
              latin: ["chatgpt", "chat gpt"], boost: false),
        entry("OpenAI", ["опен эй ай", "опенэйай"], latin: ["openai", "open ai"], boost: false),
        entry("WebSocket", ["вебсокет:m", "веб сокет:m"], latin: ["websocket"]),
        entry("GraphQL", ["граф кью эль", "графкьюэль"], latin: ["graphql"], boost: false),
        entry("README", ["ридми"]),
    ]

    /// Abbreviations said letter by letter (the model often writes them in Latin itself; these catch the rest).
    /// Not boosted: their pieces («▁эй», «▁си») are common words.
    static let abbreviations: [Entry] = [
        entry("API", ["эй пи ай", "эйпиай", "апи"], boost: false),
        entry("SDK", ["эс ди кей", "эсдикей"], boost: false),
        // «Джейсон» is a name: only «в джейсоне», «из джейсона».
        entry("JSON", [], guarded: ["джейсоне|джейсон|джейсона|джейсоном"], after: ["в", "во", "из"],
              latin: ["json"], boost: false),
        entry("YAML", ["ямл:m", "ямль|ямле|ямля"], latin: ["yaml"], boost: false),
        entry("SQL", ["эс кью эль", "эскьюэль", "эскуэль"], boost: false),
        entry("CSS", ["си эс эс", "сиэсэс"], boost: false),
        entry("HTML", ["эйч ти эм эл", "эйчтиэмэл"], boost: false),
        entry("SVG", ["эс ви джи", "эсвиджи"], boost: false),
        entry("PNG", ["пэ эн гэ", "пи эн джи", "пээнгэ"], boost: false),
        entry("PDF", ["пэ дэ эф", "пдф"], boost: false),
        entry("URL", ["ю ар эл", "юарэл"], boost: false),
        entry("UI", ["ю ай", "юай"], boost: false),
        entry("UX", ["ю икс", "юикс"], boost: false),
        entry("CI/CD", ["си ай си ди", "сиайсиди"], latin: ["ci cd", "ci/cd", "cicd"], boost: false),
        entry("MVP", ["эм ви пи", "эмвипи"], boost: false),
        entry("KPI", ["кей пи ай", "кипиай", "кейпиай"], boost: false),
        entry("QA", ["кью эй", "кьюэй"], boost: false),
        entry("GPU", ["джи пи ю", "джипию"], boost: false),
        entry("CPU", ["си пи ю", "сипию"], boost: false),
        entry("AWS", ["эй дабл ю эс", "эйдаблюэс"], boost: false),
        entry("LLM", ["эл эл эм", "элэлэм"], boost: false),
        entry("npm", ["эн пи эм", "энпиэм"], latin: ["npm"], boost: false),
    ]

    /// Jargon the model spells with the final consonant devoiced (as it sounds): only the base form, the case forms
    /// have the voiced consonant before a vowel and come out right.
    static let spelling: [Entry] = [
        entry("дашборд", ["дашборт"], boost: false),
        entry("бэклог", ["бэклок"], boost: false),
    ]

    public static let entries: [Entry] = design + development + abbreviations + spelling

    // MARK: - Terms (biasing only)

    /// Jargon written in Cyrillic: boosted in recognition, never replaced. Base forms; the decoder leaves the last
    /// two letters to the model (`GigaAMRNNTEngine.inflectionSlack`), so «деплой» also helps «деплоя», «деплоем».
    /// Short words (баг, прод, пуш) are left out: «баг» and «бак» sound the same.
    public static let terms: [String] = [
        // design
        "макет", "прототип", "вайрфрейм", "мокап", "гайдлайн", "дизайн-система", "дизайн-ревью", "компонент",
        "кернинг", "интерлиньяж", "онбординг", "автолейаут", "паддинг", "гаттер", "хендофф", "ассет", "юзабилити",
        "лендинг", "фидбек", "скриншот", "референс", "редизайн", "артборд", "мудборд", "брендбук", "айдентика",
        "тултип", "дропдаун", "чекбокс", "попап", "плейсхолдер", "хедер", "футер", "сайдбар", "ховер", "кастдев",
        "дедлайн", "инсайт",
        // development
        "деплой", "задеплоить", "коммит", "закоммитить", "замержить", "смержить", "ребейз", "пул-реквест",
        "мерж-реквест", "фича", "ревью", "код-ревью", "бэкенд", "фронтенд", "фулстек", "продакшн", "стейджинг",
        "хотфикс", "багфикс", "тикет", "спринт", "бэклог", "стендап", "ретро", "релиз", "пайплайн", "эндпоинт",
        "фреймворк", "рефакторинг", "юнит-тест", "дашборд", "репозиторий", "конфиг", "легаси", "линтер", "дебаг",
        "микросервис", "монорепа", "тимлид", "техлид", "эстимейт", "роадмап", "апрув", "ченджлог", "хардкод",
        "рантайм", "бэкап", "фолбэк", "запушить", "скрам", "канбан", "иссью",
    ]

    /// Phrases for the recognizer: `terms` and the spoken forms of boosted `entries`, without the switched-off ones
    /// (`disabled`: entry ids and terms).
    public static func biasPhrases(disabled: Set<String> = []) -> [String] {
        terms.filter { !disabled.contains($0) }
            + entries.filter { !disabled.contains($0.id) }.flatMap(\.boosted)
    }

    /// Replacement rules of the entries that are on.
    public static func rules(disabled: Set<String> = []) -> [ReplacementMap.Rule] {
        entries.filter { !disabled.contains($0.id) }.flatMap(\.rules)
    }
}
