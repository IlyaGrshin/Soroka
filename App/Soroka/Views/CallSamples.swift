#if DEBUG
import Foundation
import SorokaCalls

/// Sample calls for previews: a short 2-speaker Russian call and a 2-hour one (thousands of segments).
enum CallSamples {
    static let planning: CallTranscript = {
        let lines: [(Speaker, Double, Double, String)] = [
            (.me, 0, 2.4, "Привет! Слышно меня?"),
            (.remote(0), 3.1, 5.0, "Да, всё отлично слышно. Привет."),
            (.me, 5.6, 9.8, "Отлично. Давай быстро пройдёмся по релизу и по отчёту для клиента."),
            (.remote(0), 10.5, 16.2, "Давай. По релизу: сборку я собрала вчера вечером, тесты зелёные, осталось проверить экспорт."),
            (.remote(0), 16.6, 19.9, "И ещё нужно обновить скриншоты в описании."),
            (.me, 21.0, 26.4, "Скриншоты возьму на себя. А экспорт в субтитры проверила? Там раньше съезжали таймкоды."),
            (.remote(0), 27.2, 33.5, "Проверила на часовом звонке, таймкоды совпадают. Но в длинных репликах есть переносы, посмотрю ещё."),
            (.me, 34.1, 38.0, "Хорошо. Отчёт клиенту отправим до пятницы?"),
            (.remote(0), 38.8, 44.6, "Да, до пятницы успеем. Я подготовлю черновик к среде, ты посмотришь цифры."),
            (.me, 45.2, 47.9, "Договорились. Тогда созвонимся в среду в десять."),
            (.remote(0), 48.4, 50.1, "Отлично, до среды!"),
        ]
        return CallTranscript(
            startedAt: Calendar.current.date(byAdding: .minute, value: -45, to: .now)!, duration: 52 * 60 + 17,
            app: "Zoom", language: .ru, engine: "preview",
            segments: lines.map { TranscriptSegment(speaker: $0.0, start: $0.1, end: $0.2, text: $0.3) },
            title: "Планёрка по релизу", speakerNames: ["remote0": "Анна"])
    }()

    static let yesterday = CallTranscript(
        startedAt: Calendar.current.date(byAdding: .day, value: -1, to: .now)!, duration: 18 * 60, app: "Телемост",
        language: .ru, engine: "preview",
        segments: [
            TranscriptSegment(speaker: .me, start: 0, end: 3, text: "Добрый день, это Илья по поводу собеседования."),
            TranscriptSegment(speaker: .remote(0), start: 4, end: 8, text: "Здравствуйте! Да, давайте начнём с вашего опыта."),
            TranscriptSegment(speaker: .remote(1), start: 9, end: 12, text: "Я тоже подключусь, буду задавать технические вопросы."),
        ])

    /// ~2 hours, 3000 segments: for checking scrolling and find on long calls.
    static let long: CallTranscript = {
        let phrases = ["Давай вернёмся к метрикам за прошлую неделю.", "Здесь важно не потерять контекст.",
                       "Я бы предложил отложить это до следующего спринта.", "Согласна, но отчёт нужен до пятницы.",
                       "Посмотри, пожалуйста, задержку на длинных звонках.", "Хорошо, запишу в задачи."]
        let segments = (0..<3000).map { i in
            TranscriptSegment(speaker: i % 3 == 0 ? .me : .remote(0), start: Double(i) * 2.4, end: Double(i) * 2.4 + 2,
                              text: phrases[i % phrases.count])
        }
        return CallTranscript(startedAt: Calendar.current.date(byAdding: .day, value: -3, to: .now)!, duration: 7200,
                              app: "Google Meet", language: .ru, engine: "preview", segments: segments)
    }()

    static let all = [planning, yesterday, long]
}
#endif
