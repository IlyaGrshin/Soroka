/// Spaces and sentence marks across writing systems. Chinese and Japanese put no space between words or sentences; every
/// other language TinyASR writes does (Thai, Lao, Khmer and Burmese between phrases).
public enum TextSpacing {
    /// Marks that end a sentence (not «…», which a dictation may go on after): Latin, CJK, Arabic and Urdu, Devanagari, Burmese, Khmer, Ethiopic, Armenian.
    public static let sentenceEnds: Set<Character> = [".", "!", "?", "。", "！", "？", "．", "؟", "۔", "।", "॥", "။", "។", "።", "፧", "։"]
    /// Marks that go right after a word, with no space before them.
    public static let closing: Set<Character> = sentenceEnds.union(
        [",", ";", ":", ")", "]", "}", "»", "、", "，", "；", "：", "）", "」", "』", "】", "》", "،", "؛", "၊", "፣", "፤"])

    /// Han, kana, and their punctuation and full-width forms.
    public static func isUnspaced(_ character: Character) -> Bool {
        guard let scalar = character.unicodeScalars.first?.value else { return false }
        return switch scalar {
        case 0x3000...0x30FF, 0x31F0...0x31FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0xFF01...0xFF9F,
             0x20000...0x3FFFF: true
        default: false
        }
    }

    /// Two pieces of recognized text as one: a space between them unless one side is written without spaces.
    public static func join(_ left: String, _ right: String) -> String {
        guard let last = left.last, let first = right.first else { return left + right }
        return left + (isUnspaced(last) || isUnspaced(first) ? "" : " ") + right
    }
}
