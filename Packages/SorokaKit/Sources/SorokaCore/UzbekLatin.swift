/// The Uzbek model writes the proposed Latin alphabet (ş ç ö ğ); people and keyboards use the official one: sh ch oʻ gʻ.
public enum UzbekLatin {
    public static func official(_ text: String) -> String {
        let characters = Array(text)
        return characters.indices.reduce(into: "") { result, index in
            let character = characters[index]
            // «ŞAHAR» → «SHAHAR», but «Şahar» → «Shahar».
            let neighbour = index + 1 < characters.count && characters[index + 1].isLetter ? characters[index + 1]
                : index > 0 ? characters[index - 1] : " "
            switch character {
            case "ş": result += "sh"
            case "ç": result += "ch"
            case "ö": result += "oʻ"
            case "ğ": result += "gʻ"
            case "Ş": result += neighbour.isUppercase ? "SH" : "Sh"
            case "Ç": result += neighbour.isUppercase ? "CH" : "Ch"
            case "Ö": result += "Oʻ"
            case "Ğ": result += "Gʻ"
            default: result.append(character)
            }
        }
    }
}
