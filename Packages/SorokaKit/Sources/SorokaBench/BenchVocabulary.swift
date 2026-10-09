import Foundation
import SorokaCore
import SorokaMetrics
import SorokaText

/// Replacements applied to each `asr` hypothesis, as the app applies them to dictated text: `--vocab builtin|replace`
/// (the built-in design/development vocabulary, `BuiltinVocabulary`) and/or `--replacements <file>` ("from → to"
/// lines; they come first and win, like the user's own). Biasing (`--vocab builtin|bias`) is set up in `EngineFactory`.
enum BenchVocabulary {
    static func replacements(_ args: Arguments) throws -> ReplacementMap {
        var rules = try args.string("replacements").map {
            ReplacementMap.parse(try String(contentsOf: URL(filePath: $0), encoding: .utf8)).map { ReplacementMap.Rule(from: $0.from, to: $0.to) }
        } ?? []
        if ["builtin", "replace"].contains(args.string("vocab") ?? "") { rules += BuiltinVocabulary.rules() }
        return ReplacementMap(rules: rules)
    }

    /// `text` with the replacements applied; the time goes to `text.replace_ms`.
    static func apply(_ replacements: ReplacementMap, to text: String) -> String {
        guard !replacements.isEmpty else { return text }
        let start = Timestamp.now()
        let result = replacements.apply(text)
        PerfRecorder.shared.record("text.replace_ms", start.milliseconds(to: .now()))
        return result
    }
}
