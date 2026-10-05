import SorokaCalls
import SwiftUI

/// Stored calls (text only): list, transcript by role, export.
struct CallsView: View {
    @Environment(CallController.self) private var calls
    @State private var selection: CallTranscript.ID?
    @State private var query = ""

    private var visible: [CallTranscript] {
        guard !query.trimmingCharacters(in: .whitespaces).isEmpty else { return calls.transcripts }
        let ids = Set(calls.searchResults.map(\.callID))
        return calls.transcripts.filter { ids.contains($0.id) }
    }

    var body: some View {
        NavigationSplitView {
            List(visible, selection: $selection) { t in
                VStack(alignment: .leading) {
                    Text(t.app ?? "Звонок").font(.headline)
                    Text("\(t.startedAt.formatted(date: .abbreviated, time: .shortened)) · \(Int(t.duration / 60)) мин")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .searchable(text: $query, prompt: "Поиск по расшифровкам")
            .onChange(of: query) { _, q in calls.search(q) }
            .overlay { if visible.isEmpty { ContentUnavailableView(query.isEmpty ? "Звонков пока нет" : "Ничего не найдено", systemImage: "phone") } }
        } detail: {
            if let t = calls.transcripts.first(where: { $0.id == selection }) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(Array(t.turns.enumerated()), id: \.offset) { _, turn in
                            VStack(alignment: .leading, spacing: 2) {
                                Text("\(turn.speaker.label) · \(TimeFormat.clock(turn.start))")
                                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                                Text(turn.text).textSelection(.enabled)
                            }
                        }
                    }
                    .padding()
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .toolbar {
                    Menu("Экспорт") {
                        ForEach(ExportFormat.allCases, id: \.self) { f in
                            Button(f.rawValue.uppercased()) { calls.export(t, as: f) }
                        }
                    }
                }
            } else {
                ContentUnavailableView("Выберите звонок", systemImage: "text.bubble")
            }
        }
    }
}

enum TimeFormat {
    static func clock(_ s: Double) -> String {
        let total = Int(s)
        return String(format: "%02d:%02d", total / 60, total % 60)
    }
}
