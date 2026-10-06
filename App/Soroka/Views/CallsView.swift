import AppKit
import SorokaCalls
import SwiftUI

/// Stored calls (text only): the "Звонки" tab. Adapts `CallController` to the browser.
struct CallsView: View {
    @Environment(CallController.self) private var calls
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        CallsBrowser(library: .live(calls))
            .safeAreaInset(edge: .bottom) {
                if let status = calls.postCall {
                    PostCallProgressView(status: status)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                        .glassEffect(.regular, in: .rect(cornerRadius: 18))
                        .frame(maxWidth: 520)
                        .padding(12)
                        .transition(reduceMotion ? .opacity : .move(edge: .bottom).combined(with: .opacity))
                }
            }
            .animation(reduceMotion ? .easeOut(duration: 0.2) : .smooth, value: calls.postCall == nil)
    }
}

/// What the calls browser needs from storage: `CallController` in the app, in-memory data in previews.
@MainActor
struct CallLibrary {
    /// Newest first (as loaded by the controller).
    var transcripts: [CallTranscript]
    var hits: [CallIndex.Hit]
    var search: (String) -> Void
    /// Reads the full transcript; called off the main thread.
    var load: @Sendable (UUID) throws -> CallTranscript
    /// Persists an edited transcript (title, speaker names) to the store and the index.
    var save: (CallTranscript) throws -> Void
    /// Removes the call from the store and the index.
    var delete: (UUID) throws -> Void

    static func live(_ calls: CallController) -> Self {
        let store = calls.store
        return Self(
            transcripts: calls.transcripts,
            hits: calls.searchResults,
            search: { calls.search($0) },
            load: { try store.load($0) },
            save: { t in
                try store.save(t)
                try calls.index?.index(t)
                if let i = calls.transcripts.firstIndex(where: { $0.id == t.id }) { calls.transcripts[i] = t }
            },
            delete: { id in
                try store.delete(id)
                try calls.index?.remove(id)
                calls.transcripts.removeAll { $0.id == id }
                calls.searchResults.removeAll { $0.callID == id }
            })
    }
}

/// Sidebar selection: a call, optionally opened at a search hit's time.
struct CallSelection: Hashable {
    var id: UUID
    var at: Double?
}

/// Calls browser: sidebar of calls grouped by day (or search hits with snippets) + call card.
struct CallsBrowser: View {
    let library: CallLibrary
    @State private var selection: CallSelection?
    @State private var query = ""
    @State private var pendingDelete: CallTranscript?
    @State private var failure: (title: String, message: String)?

    /// `selection`: the call shown first (previews).
    init(library: CallLibrary, selection: CallSelection? = nil) {
        self.library = library
        _selection = State(initialValue: selection)
    }

    private var searching: Bool { !query.trimmingCharacters(in: .whitespaces).isEmpty }

    var body: some View {
        Group {
            if library.transcripts.isEmpty {
                ContentUnavailableView {
                    Label("Звонков пока нет", systemImage: "phone.bubble")
                } description: {
                    Text("Во время звонка в Zoom, Телемосте или браузере начните запись из меню Soroka. Здесь появится расшифровка. Soroka хранит только текст, без звука.")
                }
            } else {
                split
            }
        }
        .navigationTitle("Звонки")
        .navigationSubtitle(library.transcripts.isEmpty ? "" : Self.callCount(library.transcripts.count))
        .confirmationDialog("Удалить звонок «\(pendingDelete?.displayTitle ?? "")»?",
                            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
                            presenting: pendingDelete) { t in
            Button("Удалить", role: .destructive) { delete(t) }
        } message: { _ in
            Text("Расшифровка будет удалена с этого Mac. Это действие нельзя отменить.")
        }
        .alert(failure?.title ?? "", isPresented: Binding(get: { failure != nil }, set: { if !$0 { failure = nil } })) {
        } message: {
            Text(failure?.message ?? "")
        }
    }

    private var split: some View {
        NavigationSplitView {
            sidebar
                .navigationSplitViewColumnWidth(min: 240, ideal: 290, max: 400)
        } detail: {
            if let id = selection?.id, let t = library.transcripts.first(where: { $0.id == id }) {
                CallDetailView(call: t, jumpTo: selection?.at, library: library,
                               onDelete: { pendingDelete = t }, onError: { failure = ($0, $1) })
                    .id(id)
            } else {
                ContentUnavailableView("Выберите звонок", systemImage: "text.bubble",
                                       description: Text("Здесь появятся расшифровка, участники и экспорт."))
            }
        }
        .searchable(text: $query, placement: .toolbar, prompt: "Поиск по расшифровкам")
        .onAppear {
            // Open on the newest call, like Mail opens on the newest message.
            if selection == nil, let first = library.transcripts.first { selection = CallSelection(id: first.id) }
        }
    }

    private var sidebar: some View {
        List(selection: $selection) {
            if searching {
                ForEach(hitGroups, id: \.call.id) { group in
                    Section {
                        ForEach(group.hits, id: \.self) { hit in
                            SearchHitRow(hit: hit)
                                .tag(CallSelection(id: hit.callID, at: hit.start))
                        }
                    } header: {
                        Text(verbatim: "\(group.call.displayTitle) · \(group.call.startedAt.formatted(.dateTime.day().month()))")
                    }
                }
            } else {
                ForEach(dayGroups, id: \.day) { group in
                    Section(Self.dayTitle(group.day)) {
                        ForEach(group.calls) { t in
                            CallRow(call: t)
                                .tag(CallSelection(id: t.id))
                                .contextMenu {
                                    Button("Удалить…", systemImage: "trash", role: .destructive) { pendingDelete = t }
                                }
                        }
                    }
                }
            }
        }
        .task(id: query) {
            // Debounced: the index answers in milliseconds, but typing should not query on every key.
            try? await Task.sleep(for: .milliseconds(150))
            guard !Task.isCancelled else { return }
            library.search(query)
        }
        .onChange(of: searching) { _, isSearching in
            if !isSearching, let id = selection?.id { selection = CallSelection(id: id) }
        }
        .onDeleteCommand {
            if let id = selection?.id { pendingDelete = library.transcripts.first { $0.id == id } }
        }
        .overlay {
            if searching, hitGroups.isEmpty { ContentUnavailableView.search(text: query) }
        }
    }

    private func delete(_ t: CallTranscript) {
        // Like Mail: the detail moves to the next call in the list (the previous one at the end), not to an empty pane.
        let list = library.transcripts
        let neighbor = list.firstIndex { $0.id == t.id }.flatMap { i in
            i + 1 < list.count ? list[i + 1] : i > 0 ? list[i - 1] : nil
        }
        do {
            try library.delete(t.id)
            if selection?.id == t.id { selection = neighbor.map { CallSelection(id: $0.id) } }
        } catch {
            failure = (String(localized: "Не удалось удалить звонок"), error.localizedDescription)
        }
    }

    // MARK: Grouping

    private var dayGroups: [(day: Date, calls: [CallTranscript])] {
        let calendar = Calendar.current
        var out: [(day: Date, calls: [CallTranscript])] = []
        for t in library.transcripts {
            let day = calendar.startOfDay(for: t.startedAt)
            if out.last?.day == day { out[out.count - 1].calls.append(t) } else { out.append((day, [t])) }
        }
        return out
    }

    /// Hits grouped by call in index order (newest calls first), up to 5 snippets per call.
    private var hitGroups: [(call: CallTranscript, hits: [CallIndex.Hit])] {
        let byID = Dictionary(library.transcripts.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        var order: [UUID] = []
        var hits: [UUID: [CallIndex.Hit]] = [:]
        for hit in library.hits where byID[hit.callID] != nil {
            if hits[hit.callID] == nil { order.append(hit.callID) }
            if hits[hit.callID, default: []].count < 5 { hits[hit.callID, default: []].append(hit) }
        }
        return order.map { (byID[$0]!, hits[$0]!.sorted { $0.start < $1.start }) }
    }

    /// "1 звонок", "3 звонка", "12 звонков" (plural variations in the string catalog).
    static func callCount(_ n: Int) -> String {
        String(localized: "\(n) звонков", comment: "Number of calls")
    }

    static func dayTitle(_ day: Date) -> String {
        let calendar = Calendar.current
        if calendar.isDateInToday(day) { return String(localized: "Сегодня") }
        if calendar.isDateInYesterday(day) { return String(localized: "Вчера") }
        let sameYear = calendar.isDate(day, equalTo: .now, toGranularity: .year)
        let style = Date.FormatStyle.dateTime.weekday(.wide).day().month(.wide)
        let title = sameYear ? day.formatted(style) : day.formatted(style.year())
        // "Пятница, 2 октября": only the first letter is capitalized.
        return title.prefix(1).uppercased(with: .current) + title.dropFirst()
    }
}

/// Sidebar row: title, time, duration, speakers.
struct CallRow: View {
    let call: CallTranscript

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline) {
                Text(call.displayTitle).font(.headline).lineLimit(1)
                Spacer(minLength: 4)
                Text(call.startedAt, format: .dateTime.hour().minute())
                    .font(.subheadline).foregroundStyle(.secondary).monospacedDigit().contentTransition(.numericText())
            }
            Text(verbatim: details)
                .lineLimit(1)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .combine)
    }

    /// «Zoom · 12 мин · Я, Анна»: only the parts that exist, so no separator dangles.
    private var details: String {
        var parts: [String] = []
        if call.title?.isEmpty == false, let app = call.app { parts.append(app) }
        parts.append(TimeFormat.duration(call.duration))
        let speakers = call.speakers.map(call.name(of:)).joined(separator: ", ")
        if !speakers.isEmpty { parts.append(speakers) }
        // Each part isolated (FSI…PDI): an Arabic app name doesn't flip the order of the whole line.
        return parts.map { "\u{2068}\($0)\u{2069}" }.joined(separator: " · ")
    }
}

/// Sidebar row for a full-text hit: speaker, time and the snippet with matched words highlighted.
struct SearchHitRow: View {
    let hit: CallIndex.Hit

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text(verbatim: hit.speaker).lineLimit(1)
                Text(verbatim: "· \(TranscriptExport.clock(hit.start))")
                    .monospacedDigit()
                    .fixedSize()
            }
            .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            Text(Self.highlighted(hit.snippet)).font(.subheadline).lineLimit(3)
        }
        .padding(.vertical, 2)
    }

    /// FTS5 `snippet()` marks matches with "[" … "]".
    static func highlighted(_ snippet: String) -> AttributedString {
        var out = AttributedString()
        var rest = Substring(snippet)
        while let open = rest.firstIndex(of: "["), let close = rest[open...].firstIndex(of: "]") {
            out += AttributedString(rest[..<open])
            var match = AttributedString(rest[rest.index(after: open)..<close])
            match.font = .subheadline.bold()
            match.foregroundColor = .accentColor
            out += match
            rest = rest[rest.index(after: close)...]
        }
        out += AttributedString(rest)
        return out
    }
}

enum TimeFormat {
    static func clock(_ s: Double) -> String { TranscriptExport.clock(s) }

    /// "45 с", "12 мин", "1 ч 5 мин" in the UI language.
    static func duration(_ s: Double) -> String {
        let total = Int(s.rounded())
        if total < 60 { return Duration.seconds(total).formatted(.units(allowed: [.seconds], width: .abbreviated)) }
        return Duration.seconds(total / 60 * 60).formatted(.units(allowed: [.hours, .minutes], width: .abbreviated))
    }
}

#if DEBUG
/// In-memory library for previews.
private struct PreviewBrowser: View {
    @State private var transcripts: [CallTranscript]
    @State private var hits: [CallIndex.Hit] = []

    init(transcripts: [CallTranscript]) { _transcripts = State(initialValue: transcripts) }

    var body: some View {
        CallsBrowser(library: CallLibrary(
            transcripts: transcripts, hits: hits,
            search: { q in
                hits = transcripts.flatMap { t in
                    t.turns.filter { $0.text.localizedCaseInsensitiveContains(q) }.map {
                        CallIndex.Hit(callID: t.id, speaker: t.name(of: $0.speaker), start: $0.start,
                                      snippet: $0.text.replacingOccurrences(of: q, with: "[\(q)]", options: .caseInsensitive))
                    }
                }
            },
            load: { [transcripts] id in transcripts.first { $0.id == id }! },
            save: { t in if let i = transcripts.firstIndex(where: { $0.id == t.id }) { transcripts[i] = t } },
            delete: { id in transcripts.removeAll { $0.id == id } }))
    }
}

#Preview("Звонки") {
    PreviewBrowser(transcripts: CallSamples.all).frame(width: 1000, height: 680)
}

#Preview("Звонки — выбран звонок") {
    CallsBrowser(library: CallLibrary(transcripts: CallSamples.all, hits: [], search: { _ in },
                                      load: { id in CallSamples.all.first { $0.id == id }! }, save: { _ in }, delete: { _ in }),
                 selection: CallSelection(id: CallSamples.planning.id))
        .frame(width: 1000, height: 680)
}

#Preview("Звонков нет") {
    PreviewBrowser(transcripts: []).frame(width: 800, height: 500)
}
#endif
