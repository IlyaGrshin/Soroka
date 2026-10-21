import Testing
@testable import SorokaText

/// Chat style (capital letters off): the dictation's last sentence goes in without its period.
@Suite struct FinalPeriodHoldTests {
    /// Inserts `pieces` through the hold and returns the field.
    static func field(_ pieces: [String], enabled: Bool = true) -> String {
        var hold = FinalPeriodHold(enabled: enabled)
        var field = ""
        for piece in pieces { field += hold.insert(piece) }
        hold.finish()
        return field
    }

    @Test func lastSentenceHasNoPeriod() {
        #expect(Self.field(["привет, как дела."]) == "привет, как дела")
        #expect(Self.field(["привет.", " как дела."]) == "привет. как дела")
        // Live chunks: the period of a sentence that is not the last comes back with the next words.
        #expect(Self.field(["ну что.", " идём", " завтра."]) == "ну что. идём завтра")
        #expect(Self.field(["ок", "."]) == "ок")
    }

    @Test func otherEndingsStay() {
        #expect(Self.field(["правда?"]) == "правда?")
        #expect(Self.field(["вот!"]) == "вот!")
        #expect(Self.field(["ну..."]) == "ну...")
        #expect(Self.field(["ну…"]) == "ну…")
    }

    @Test func disabledChangesNothing() {
        #expect(Self.field(["Привет.", " Как дела."], enabled: false) == "Привет. Как дела.")
    }

    @Test func correctionTargetsWhatIsInTheField() {
        var hold = FinalPeriodHold(enabled: true)
        #expect(hold.insert(" завтра пойдём.") == " завтра пойдём")
        // The cursor wants « завтра пойдём.» → « завтра пойдем.»: the field has it without the held period.
        let (inField, replacement) = hold.correct(inserted: " завтра пойдём.", final: " завтра пойдем.")
        #expect(inField == " завтра пойдём")
        #expect(replacement == " завтра пойдем")
        #expect(hold.holding)
        #expect(hold.insert(" ладно") == ". ладно")
    }

    @Test func wholeTextStyle() {
        let chat = TextStyle(capitalization: false)
        #expect(chat.applyToWhole("Привет. Как дела.") == "привет. как дела")
        #expect(chat.apply("Привет. Как дела.") == "привет. как дела.") // a piece keeps its period
        #expect(TextStyle.standard.applyToWhole("Привет.") == "Привет.")
        #expect(TextStyle(punctuation: false, capitalization: false).applyToWhole("Привет.") == "привет")
    }
}
