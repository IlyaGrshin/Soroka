import Carbon
import SorokaCore
import SorokaDelivery
import SwiftUI

/// Names, flags and this Mac's suggestions for the languages of `ModelDelivery.languageChoices`.
@MainActor
enum LanguageNames {
    /// The language in its own name: «Русский», «English», «日本語».
    static func endonym(_ code: String) -> String {
        let code = ModelDelivery.language(of: code)
        return capitalized(Locale(identifier: code).localizedString(forIdentifier: code) ?? code, Locale(identifier: code))
    }

    /// The name in the app's language, when it differs from the language's own.
    static func translated(_ code: String) -> String? {
        let name = name(ModelDelivery.language(of: code), in: Locale(identifier: Bundle.main.preferredLocalizations.first ?? "en"))
        return name == endonym(code) ? nil : name
    }

    private static func name(_ code: String, in locale: Locale) -> String {
        // The system calls Kurmanji just «Kurdish».
        if code == Language.ku.rawValue { return String(localized: "Курдский (курманджи)", comment: "Language name: Northern Kurdish") }
        return capitalized(locale.localizedString(forIdentifier: code) ?? code, locale)
    }

    private static func capitalized(_ text: String, _ locale: Locale) -> String {
        // Georgian capitals exist, but a word never starts with one.
        locale.language.languageCode == .georgian ? text : text.prefix(1).uppercased(with: locale) + text.dropFirst()
    }

    /// Flag emoji of the country the language is mostly written in; a globe where no single country stands for it.
    static func flag(_ code: String) -> String {
        let code = ModelDelivery.language(of: code)
        switch Language(rawValue: code) {
        case .en: return "🇺🇸"
        case .pt: return "🇵🇹"
        case .ar, .ba, .ckb, .ku, .tt, .zhHant, nil: return "🌐"
        default: break
        }
        guard let region = Locale.Language(identifier: Locale.Language(identifier: code).maximalIdentifier).region?.identifier else { return "🌐" }
        return String(String.UnicodeScalarView(region.unicodeScalars.compactMap { UnicodeScalar(0x1F1E6 + $0.value - 65) }))
    }

    /// Found by its own name, its name in the app's language or in English, or its code.
    static func matches(_ code: String, _ query: String) -> Bool {
        let language = ModelDelivery.language(of: code)
        return [endonym(code), translated(code) ?? "", name(language, in: Locale(identifier: "en"))]
            .contains { $0.localizedStandardContains(query) } || language.lowercased() == query.lowercased()
    }

    /// What the system's languages, region and enabled keyboards suggest.
    static let suggestions = LanguageSuggestions(preferred: Locale.preferredLanguages, keyboards: keyboardLanguages(),
                                                 region: Locale.current.region?.identifier)

    /// The main language of each enabled keyboard.
    private static func keyboardLanguages() -> [String] {
        let filter = [kTISPropertyInputSourceCategory as String: kTISCategoryKeyboardInputSource as String] as CFDictionary
        guard let sources = TISCreateInputSourceList(filter, false)?.takeRetainedValue() as? [TISInputSource] else { return [] }
        return sources.compactMap { source in
            guard let pointer = TISGetInputSourceProperty(source, kTISPropertyInputSourceLanguages) else { return nil }
            return (Unmanaged<CFArray>.fromOpaque(pointer).takeUnretainedValue() as? [String])?.first
        }
    }

    /// The languages of `first` (selection codes) and the suggested ones, in the suggestions' order, then the rest by
    /// name. A language's two models stay together.
    static func ordered(_ choices: [ModelDelivery.LanguageChoice], first: Set<String> = []) -> [ModelDelivery.LanguageChoice] {
        let suggested = suggestions.suggested.map(\.rawValue)
        let first = Set(first.map(ModelDelivery.language(of:)))
        func rank(_ code: String) -> Int {
            let language = ModelDelivery.language(of: code)
            return suggested.firstIndex(of: language) ?? (first.contains(language) ? suggested.count : suggested.count + 1)
        }
        // The sort is not stable: large before small model by the original index.
        return choices.enumerated().map { (choice: $1, index: $0, rank: rank($1.id), name: translated($1.id) ?? endonym($1.id)) }
            .sorted {
                if $0.rank != $1.rank { return $0.rank < $1.rank }
                let order = $0.name.localizedStandardCompare($1.name)
                return order == .orderedSame ? $0.index < $1.index : order == .orderedAscending
            }
            .map(\.choice)
    }
}

/// Every language with a search field, for onboarding and Settings → Языки → «Добавить язык…». The order is fixed while
/// the list is open, so a ticked row stays under the pointer.
struct LanguageList: View {
    var delivery = ModelDelivery.shared
    let height: CGFloat
    /// After a language was ticked or unticked.
    var changed: () -> Void = {}
    @State private var choices: [ModelDelivery.LanguageChoice] = []
    @State private var query = ""

    var body: some View {
        let query = query.trimmingCharacters(in: .whitespaces)
        let shown = query.isEmpty ? choices : choices.filter { LanguageNames.matches($0.id, query) }
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").onboardingSecondary().accessibilityHidden(true)
                TextField("Найти язык", text: $query)
                    .textFieldStyle(.plain)
                    .onExitCommand { self.query = "" }
                if !query.isEmpty {
                    Button("Очистить", systemImage: "xmark.circle.fill") { self.query = "" }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.plain)
                        .onboardingSecondary()
                }
            }
            .font(OnboardingFont.text)
            .padding(.horizontal, 12)
            .frame(height: 34)
            Divider()
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(shown) { choice in
                        if choice.id != shown.first?.id { Divider().padding(.leading, 12) }
                        cell(choice)
                    }
                }
            }
            .frame(height: height)
            .overlay {
                if shown.isEmpty, !choices.isEmpty { Text("Такого языка пока нет").font(OnboardingFont.text).onboardingSecondary() }
            }
        }
        .onAppear { if choices.isEmpty { choices = LanguageNames.ordered(delivery.languageChoices, first: delivery.selection) } }
    }

    private func cell(_ choice: ModelDelivery.LanguageChoice) -> some View {
        let quality = LanguageTilesSection.quality(choice, delivery)
        return ChoiceCell(leading: LanguageNames.flag(choice.id), title: LanguageNames.endonym(choice.id),
                          secondary: LanguageNames.translated(choice.id), subtitle: quality,
                          selected: delivery.selection.contains(choice.id)) {
            delivery.toggle(choice)
            changed()
        } detail: {
            PackStatus(id: choice.pack.id, delivery: delivery, compact: true, showsSize: quality == nil).fixedSize()
        }
        .disabled(delivery.isRunning)
    }
}
