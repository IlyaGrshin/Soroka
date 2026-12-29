import Foundation
@testable import SorokaCore
@testable import SorokaText
import Testing

/// Dictated text in scripts without spaces or with their own punctuation.
struct WritingSystemTests {
    @Test func piecesJoinByScript() {
        #expect(TextSpacing.join("Привет.", "Как дела?") == "Привет. Как дела?")
        #expect(TextSpacing.join("你好。", "今天天气很好。") == "你好。今天天气很好。")
        #expect(TextSpacing.join("今日は", "カタカナ") == "今日はカタカナ")
        #expect(TextSpacing.join("안녕하세요.", "반갑습니다.") == "안녕하세요. 반갑습니다.")
        #expect(TextSpacing.join("สวัสดี", "ครับ") == "สวัสดี ครับ")
        #expect(TextSpacing.join("مرحبا", "كيف حالك؟") == "مرحبا كيف حالك؟")
        #expect(TextSpacing.join("", "abc") == "abc")
        #expect(TextSpacing.join("abc", "") == "abc")
    }

    @Test func insertionFollowsTheScript() {
        #expect(InsertionFormatter.format("世界。", precedingText: "你好，") == "世界。")
        #expect(InsertionFormatter.format("世界", precedingText: "你好") == "世界")
        #expect(InsertionFormatter.format("كيف حالك", precedingText: "مرحبا،") == " كيف حالك")
        #expect(InsertionFormatter.format("؟", precedingText: "كيف حالك") == "؟")
        // A sentence ended by any script's mark: the capital stays; «…» as before does not end one.
        #expect(InsertionFormatter.format("Привет", precedingText: "你好。") == "Привет")
        #expect(InsertionFormatter.format("Привет", precedingText: "नमस्ते।") == " Привет")
        #expect(InsertionFormatter.format("Привет", precedingText: "ну…") == " привет")
    }

    @Test func punctuationOff() {
        let style = TextStyle(punctuation: false)
        #expect(style.apply("你好，世界。今天很好！") == "你好 世界 今天很好")
        #expect(style.apply("مرحبا، كيف حالك؟") == "مرحبا كيف حالك")
        #expect(style.apply("नमस्ते।") == "नमस्ते")
        #expect(style.apply("Стоит 3.5, да.") == "Стоит 3.5 да")
    }

    @Test func finalPeriodOfTheScript() {
        var hold = FinalPeriodHold(enabled: true)
        #expect(hold.insert("你好。") == "你好")
        #expect(hold.insert("世界。") == "。世界")
        hold.finish()
        #expect(!hold.holding)
        #expect(TextStyle(capitalization: false).applyToWhole("नमस्ते।") == "नमस्ते")
    }

    @Test func uzbekInTheOfficialAlphabet() {
        #expect(UzbekLatin.official("Çunki şu oyda uçiş-qöniş yölagi, ANQARA ŞAHRI, Özbekiston") == "Chunki shu oyda uchish-qoʻnish yoʻlagi, ANQARA SHAHRI, Oʻzbekiston")
    }
}
