/// Chat style (`TextStyle.dropsFinalPeriod`): the dictation's last sentence goes in without its period. Text is inserted
/// while the user speaks, so whether a period is the last one is known only when the next text arrives or the key is
/// released: a trailing «.» of each insertion is held back and put in front of the next one; `finish` drops it.
///
/// The field always holds the intended text minus at most that one held period, so a live-insertion correction
/// (`LiveInsertionStep.correct`) is translated to what is really before the caret (`correct`).
public struct FinalPeriodHold: Sendable, Equatable {
    public let enabled: Bool
    /// The period (of the text's script: «.», «。», «।») that belongs at the end of the field's text but was not inserted.
    private var held: Character?
    public var holding: Bool { held != nil }

    public init(enabled: Bool) { self.enabled = enabled }

    /// What to insert for `text`: the held period first, `text` without its own final period (held now).
    public mutating func insert(_ text: String) -> String {
        guard enabled, !text.isEmpty else { return text }
        var out = held.map { String($0) + text } ?? text
        held = Self.endsWithPeriod(out) ? out.removeLast() : nil
        return out
    }

    /// A correction of `inserted` (as the cursor inserted it) into `final`: the text really before the caret and its
    /// replacement, which holds back `final`'s period in turn.
    public mutating func correct(inserted: String, final: String) -> (inField: String, replacement: String) {
        guard enabled else { return (inserted, final) }
        var inField = inserted
        if holding, Self.endsWithPeriod(inField) { inField.removeLast() }
        held = nil
        return (inField, insert(final))
    }

    /// The key is up: a held period was the last one and stays out.
    public mutating func finish() { held = nil }

    private static let periods: Set<Character> = ["。", "۔", "।", "။", "។", "።", "։"]

    /// A sentence period, not «...» (an ellipsis is meant). An abbreviation at the very end («и т.д.») loses its last
    /// point like a sentence.
    static func endsWithPeriod(_ text: String) -> Bool {
        guard let last = text.last else { return false }
        if periods.contains(last) { return true }
        guard last == "." else { return false }
        return !text.dropLast().hasSuffix(".")
    }
}
