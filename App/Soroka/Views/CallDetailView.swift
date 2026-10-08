import AppKit
import SorokaCalls
import SwiftUI
import UniformTypeIdentifiers

/// One speaker turn as shown (consecutive segments of a speaker merged, see `CallTranscript.turns`).
struct TurnRow: Identifiable, Sendable {
    let id: Int
    let speaker: Speaker
    let start: Double
    let text: String
}

/// The n-th occurrence of the find query in a row.
struct FindMatch: Hashable, Sendable {
    let row: Int
    let occurrence: Int
}

/// Call card: editable header, summary slot, transcript by speaker turns with in-call find, export, delete.
struct CallDetailView: View {
    /// The list's copy: shown in the header until the full transcript is loaded.
    let call: CallTranscript
    /// Search hit time to scroll to.
    let jumpTo: Double?
    let library: CallLibrary
    let onDelete: () -> Void
    let onError: (_ title: String, _ message: String) -> Void

    @State private var transcript: CallTranscript?
    @State private var rows: [TurnRow] = []
    @State private var position = ScrollPosition(idType: Int.self)
    @State private var flashRow: Int?
    @State private var titleDraft = ""
    @FocusState private var titleFocused: Bool

    @State private var findVisible = false
    @State private var findQuery = ""
    @State private var matches: [FindMatch] = []
    @State private var current = 0
    @FocusState private var findFocused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var shown: CallTranscript { transcript ?? call }
    private var activeQuery: String? {
        findVisible && !findQuery.trimmingCharacters(in: .whitespaces).isEmpty ? findQuery : nil
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                CallHeader(call: shown, titleDraft: $titleDraft, titleFocused: $titleFocused, onRename: rename,
                           nameTaken: nameTaken)
                    .padding(.bottom, 20)
                SummarySection(slot: SummarySlot(shown))
                    .padding(.bottom, 28)
                Text("Расшифровка")
                    .font(.title3.weight(.semibold))
                    .padding(.bottom, 6)
                if transcript == nil {
                    ProgressView().controlSize(.small).padding(.vertical, 24).frame(maxWidth: .infinity)
                } else if rows.isEmpty {
                    Text("В этом звонке не распознано ни одной реплики.").foregroundStyle(.secondary).padding(.vertical, 12)
                }
                ForEach(rows) { row in
                    TurnView(row: row, name: shown.name(of: row.speaker), query: activeQuery,
                             currentOccurrence: currentOccurrence(in: row.id), flashed: flashRow == row.id,
                             onRename: { rename(row.speaker, $0) }, nameTaken: { nameTaken($0, row.speaker) })
                }
            }
            .scrollTargetLayout()
            .padding(.horizontal, 28)
            .padding(.vertical, 20)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .scrollPosition($position, anchor: .center)
        .safeAreaInset(edge: .top, spacing: 0) {
            if findVisible {
                FindBar(query: $findQuery, focused: $findFocused, count: matches.count, current: current,
                        onNext: { step(1) }, onPrevious: { step(-1) }, onClose: closeFind)
                    .padding(.top, 8)
                    .padding(.horizontal, 16)
                    .transition(reduceMotion ? .opacity : .move(edge: .top).combined(with: .opacity))
            }
        }
        .animation(reduceMotion ? .easeOut(duration: 0.2) : .snappy(duration: 0.2), value: findVisible)
        .softScrollEdge(.top)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button("Найти в звонке", systemImage: "text.magnifyingglass", action: showFind)
                    .keyboardShortcut("f")
                    .help("Найти в звонке (⌘F)")
            }
            // macOS 15 toolbars have no glass groups to separate: the items just sit side by side.
            if #available(macOS 26, *) { ToolbarSpacer(.fixed, placement: .primaryAction) }
            ToolbarItemGroup(placement: .primaryAction) {
                Menu("Экспорт", systemImage: "square.and.arrow.up") {
                    ForEach(ExportFormat.allCases, id: \.self) { format in
                        Button { export(format) } label: { Text(verbatim: "\(format.title) (.\(format.rawValue))") }
                    }
                }
                .help("Экспортировать расшифровку")
                .disabled(transcript == nil)
                Button("Удалить звонок", systemImage: "trash", role: .destructive, action: onDelete)
                    .help("Удалить звонок")
            }
        }
        .task { await load() }
        .task(id: activeQuery) { await find() }
        .onChange(of: jumpTo) { _, at in if let at { jump(to: at) } }
        .onChange(of: titleFocused) { _, focused in if !focused { commitTitle() } }
        .onSubmit(of: .text) { if titleFocused { commitTitle() } }
    }

    // MARK: Loading

    private func load() async {
        let id = call.id, fallback = call, read = library.load
        // Decoding and merging thousands of segments stays off the main thread.
        let (t, rows) = await Task.detached(priority: .userInitiated) {
            let t = (try? read(id)) ?? fallback
            let rows = t.turns.enumerated().map { TurnRow(id: $0.offset, speaker: $0.element.speaker, start: $0.element.start, text: $0.element.text) }
            return (t, rows)
        }.value
        transcript = t
        self.rows = rows
        titleDraft = t.title ?? ""
        if let jumpTo { jump(to: jumpTo) }
    }

    private func jump(to time: Double) {
        guard let row = rows.last(where: { $0.start <= time + 0.5 }) ?? rows.first else { return }
        position.scrollTo(id: row.id, anchor: .center)
        flashRow = row.id
        Task {
            try? await Task.sleep(for: .seconds(1.6))
            withAnimation(.easeOut(duration: 0.4)) { if flashRow == row.id { flashRow = nil } }
        }
    }

    // MARK: Editing

    private func persist(_ t: CallTranscript) {
        do {
            try library.save(t)
            transcript = t
        } catch {
            onError(String(localized: "Не удалось сохранить изменения"), error.localizedDescription)
        }
    }

    private func rename(_ speaker: Speaker, _ name: String?) {
        guard var t = transcript else { return }
        t.rename(speaker, to: name)
        if t.speakerNames != transcript?.speakerNames { persist(t) }
    }

    /// Name of the other participant already called `name`, if renaming `speaker` would duplicate it.
    private func nameTaken(_ name: String, _ speaker: Speaker) -> String? {
        shown.speaker(named: name, other: speaker).map(shown.name(of:))
    }

    private func commitTitle() {
        guard var t = transcript else { return }
        let old = t.title
        t.retitle(titleDraft)
        guard t.title != old else { return }
        persist(t)
    }

    // MARK: Find

    private func showFind() {
        findVisible = true
        findFocused = true
    }

    private func closeFind() {
        findVisible = false
        findFocused = false
    }

    private func find() async {
        guard let query = activeQuery else { matches = []; return }
        try? await Task.sleep(for: .milliseconds(120))
        guard !Task.isCancelled else { return }
        let rows = rows
        let found = await Task.detached(priority: .userInitiated) {
            rows.flatMap { row in
                TurnView.ranges(of: query, in: row.text).indices.map { FindMatch(row: row.id, occurrence: $0) }
            }
        }.value
        guard !Task.isCancelled else { return }
        matches = found
        current = 0
        if let first = found.first { position.scrollTo(id: first.row, anchor: .center) }
    }

    private func step(_ delta: Int) {
        guard !matches.isEmpty else { return }
        current = (current + delta + matches.count) % matches.count
        position.scrollTo(id: matches[current].row, anchor: .center)
    }

    private func currentOccurrence(in row: Int) -> Int? {
        guard matches.indices.contains(current), matches[current].row == row else { return nil }
        return matches[current].occurrence
    }

    // MARK: Export

    private func export(_ format: ExportFormat) {
        guard let t = transcript else { return }
        let panel = NSSavePanel()
        let date = t.startedAt.formatted(.dateTime.year().month(.twoDigits).day(.twoDigits))
        // File names are limited to 255 bytes: a long title is cut (Cyrillic takes 2 bytes per letter).
        let title = t.displayTitle.count > 100 ? t.displayTitle.prefix(99) + "…" : t.displayTitle
        panel.nameFieldStringValue = "\(title) \(date).\(format.rawValue)"
            .replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        if let type = UTType(filenameExtension: format.rawValue) { panel.allowedContentTypes = [type] }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try TranscriptExport.render(t, as: format).write(to: url, atomically: true, encoding: .utf8)
        } catch {
            onError(String(localized: "Не удалось экспортировать расшифровку"), error.localizedDescription)
        }
    }
}

// MARK: - Header

struct CallHeader: View {
    let call: CallTranscript
    @Binding var titleDraft: String
    var titleFocused: FocusState<Bool>.Binding
    let onRename: (Speaker, String?) -> Void
    /// The other participant's name when a new name would duplicate it.
    let nameTaken: (String, Speaker) -> String?

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Wraps up to four lines (Return still commits); a longer title scrolls inside the field.
            TextField("Название", text: $titleDraft, prompt: Text(call.app ?? String(localized: "Звонок", comment: "Default call title")),
                      axis: .vertical)
                .lineLimit(1...4)
                .textFieldStyle(.plain)
                .font(.largeTitle.weight(.bold))
                .focused(titleFocused)
                .help("Нажмите, чтобы переименовать звонок")
                .onChange(of: titleDraft) { _, new in
                    if new.count > CallTranscript.maxTitleLength { titleDraft = String(new.prefix(CallTranscript.maxTitleLength)) }
                }
            HStack(spacing: 14) {
                if let app = call.app { Label(app, systemImage: "app.badge") }
                Label(call.startedAt.formatted(.dateTime.weekday(.wide).day().month(.wide).year().hour().minute()),
                      systemImage: "calendar")
                Label(TimeFormat.duration(call.duration), systemImage: "clock")
            }
            .font(.callout)
            .foregroundStyle(.secondary)
            .labelStyle(.titleAndIcon)
            if !call.speakers.isEmpty {
                // Chips wrap onto more lines; a long name is cut with «…» (the full name is in the tooltip).
                WordFlow(spacing: 8, lineSpacing: 6) {
                    ForEach(call.speakers, id: \.self) { speaker in
                        SpeakerChip(speaker: speaker, name: call.name(of: speaker),
                                    renamed: call.speakerNames[speaker.key] != nil,
                                    onRename: { onRename(speaker, $0) }, nameTaken: { nameTaken($0, speaker) })
                    }
                }
                .padding(.top, 2)
            }
        }
    }
}

/// Participant pill; click to rename.
struct SpeakerChip: View {
    let speaker: Speaker
    let name: String
    let renamed: Bool
    let onRename: (String?) -> Void
    let nameTaken: (String) -> String?
    @State private var renaming = false

    var body: some View {
        Button { renaming = true } label: {
            HStack(spacing: 6) {
                Circle().fill(speaker.tint).frame(width: 8, height: 8)
                Text(name)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            .frame(maxWidth: 220, alignment: .leading)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(speaker.tint.opacity(0.14), in: .capsule)
            .contentShape(.capsule)
        }
        .buttonStyle(.plain)
        .help(Text("Переименовать «\(name)»"))
        .popover(isPresented: $renaming, arrowEdge: .bottom) {
            SpeakerRenameForm(speaker: speaker, name: name, renamed: renamed, onRename: onRename, nameTaken: nameTaken)
        }
    }
}

struct SpeakerRenameForm: View {
    let speaker: Speaker
    let name: String
    let renamed: Bool
    let onRename: (String?) -> Void
    /// The other participant's name when `draft` would duplicate it.
    let nameTaken: (String) -> String?
    @State private var draft = ""
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let taken = nameTaken(draft)
        VStack(alignment: .leading, spacing: 10) {
            Text("Имя участника").font(.headline)
            TextField(speaker.label, text: $draft)
                .textFieldStyle(.roundedBorder)
                .onSubmit(save)
                .onChange(of: draft) { _, new in
                    if new.count > CallTranscript.maxSpeakerNameLength {
                        draft = String(new.prefix(CallTranscript.maxSpeakerNameLength))
                    }
                }
            Group {
                if let taken {
                    Label("Так уже зовут участника «\(taken)». Введите другое имя.", systemImage: "exclamationmark.circle.fill")
                        .foregroundStyle(.orange)
                } else {
                    Text("Изменится во всех репликах этого звонка, в поиске и в экспорте.")
                        .foregroundStyle(.secondary)
                }
            }
            .font(.caption)
            .fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Вернуть «\(speaker.label)»") { onRename(nil); dismiss() }
                    .disabled(!renamed)
                Spacer()
                Button("Готово", action: save)
                    .keyboardShortcut(.defaultAction)
                    .disabled(taken != nil)
            }
        }
        .padding(14)
        .frame(width: 290)
        .onAppear { draft = renamed ? name : "" }
    }

    private func save() {
        guard nameTaken(draft) == nil else { return }
        onRename(draft)
        dismiss()
    }
}

// MARK: - Summary slot

/// What the summary card shows. Today only `.pending`: the on-device summary model is not integrated yet;
/// `.ready` is the shape it will fill (overview, decisions, action items).
enum SummarySlot: Equatable {
    case pending
    case ready(overview: String, decisions: [String], actionItems: [String])

    init(_ t: CallTranscript) {
        if let summary = t.summary, !summary.isEmpty {
            self = .ready(overview: summary, decisions: [], actionItems: [])
        } else {
            self = .pending
        }
    }
}

struct SummarySection: View {
    let slot: SummarySlot

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Кратко", systemImage: "sparkles")
                .font(.headline)
            switch slot {
            case .pending:
                Text("Появится позже")
                    .foregroundStyle(.secondary)
                Text("Soroka будет составлять краткое содержание, решения и задачи из расшифровки прямо на этом Mac.")
                    .font(.callout).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            case let .ready(overview, decisions, actionItems):
                Text(overview).textSelection(.enabled)
                if !decisions.isEmpty {
                    list("Решения", decisions, icon: "checkmark.seal")
                }
                if !actionItems.isEmpty {
                    list("Задачи", actionItems, icon: "circle")
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.fill.quinary, in: .rect(cornerRadius: 14))
    }

    private func list(_ title: LocalizedStringKey, _ items: [String], icon: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.subheadline.weight(.semibold)).padding(.top, 4)
            ForEach(items, id: \.self) { Label($0, systemImage: icon).textSelection(.enabled) }
        }
    }
}

// MARK: - Turn

struct TurnView: View {
    let row: TurnRow
    let name: String
    let query: String?
    let currentOccurrence: Int?
    let flashed: Bool
    let onRename: (String?) -> Void
    let nameTaken: (String) -> String?
    @State private var hovering = false
    @State private var renaming = false
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                Button { renaming = true } label: {
                    HStack(spacing: 6) {
                        // Colour only on the dot: names in palette colours fail contrast.
                        Circle().fill(row.speaker.tint).frame(width: 8, height: 8)
                        Text(name).font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                    }
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .help("Переименовать участника")
                .popover(isPresented: $renaming, arrowEdge: .bottom) {
                    SpeakerRenameForm(speaker: row.speaker, name: name, renamed: name != row.speaker.label, onRename: onRename,
                                      nameTaken: nameTaken)
                }
                Text(TimeFormat.clock(row.start))
                    .font(.caption).monospacedDigit().contentTransition(.numericText()).foregroundStyle(.secondary)
                Spacer()
                CopyButton(title: "Скопировать реплику", copied: $copied) { Self.copy(row.text) }
                    .opacity(hovering || copied ? 1 : 0)
            }
            Text(attributed)
                .textSelection(.enabled)
                .lineSpacing(2)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.leading, 14)
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 8)
        .background(flashed ? Color.accentColor.opacity(0.12) : hovering ? Color.primary.opacity(0.04) : .clear,
                    in: .rect(cornerRadius: 8))
        .padding(.horizontal, -8)
        .onHover { hovering = $0 }
        .contextMenu {
            Button("Скопировать реплику", systemImage: "doc.on.doc") { Self.copy(row.text); copied = true }
            Button("Скопировать с именем и временем") {
                Self.copy("[\(TimeFormat.clock(row.start))] \(name): \(row.text)")
                copied = true
            }
            Divider()
            Button("Переименовать «\(name)»…", systemImage: "pencil") { renaming = true }
        }
    }

    private var attributed: AttributedString {
        guard let query else { return AttributedString(row.text) }
        var out = AttributedString(row.text)
        for (k, range) in Self.ranges(of: query, in: row.text).enumerated() {
            guard let r = Range(range, in: out) else { continue }
            out[r].backgroundColor = k == currentOccurrence ? Color.orange : Color.yellow.opacity(0.55)
            out[r].foregroundColor = Color.black
        }
        return out
    }

    /// Case- and diacritic-insensitive (ё = е) occurrences.
    nonisolated static func ranges(of query: String, in text: String) -> [Range<String.Index>] {
        var out: [Range<String.Index>] = []
        var from = text.startIndex
        while from < text.endIndex,
              let r = text.range(of: query, options: [.caseInsensitive, .diacriticInsensitive], range: from..<text.endIndex),
              !r.isEmpty {
            out.append(r)
            from = r.upperBound
        }
        return out
    }

    static func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}

// MARK: - Find bar

struct FindBar: View {
    @Binding var query: String
    var focused: FocusState<Bool>.Binding
    let count: Int
    let current: Int
    let onNext: () -> Void
    let onPrevious: () -> Void
    let onClose: () -> Void

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
            TextField("Найти в звонке", text: $query)
                .textFieldStyle(.plain)
                .focused(focused)
                .onSubmit(onNext)
                .onKeyPress(.return, phases: .down) { press in
                    guard press.modifiers.contains(.shift) else { return .ignored }
                    onPrevious()
                    return .handled
                }
                .onExitCommand(perform: onClose)
            if !query.isEmpty {
                (count == 0 ? Text("Нет совпадений") : Text("\(current + 1) из \(count)", comment: "Find in call: current match of total"))
                    .font(.callout).numericValue(count * 100_000 + current).foregroundStyle(.secondary)
                    .fixedSize()
            }
            Button("Предыдущее", systemImage: "chevron.up", action: onPrevious)
                .keyboardShortcut("g", modifiers: [.command, .shift])
                .help("Предыдущее совпадение (⇧⌘G)")
                .disabled(count == 0)
            Button("Следующее", systemImage: "chevron.down", action: onNext)
                .keyboardShortcut("g", modifiers: .command)
                .help("Следующее совпадение (⌘G)")
                .disabled(count == 0)
            Button("Закрыть", systemImage: "xmark.circle.fill", action: onClose)
                .keyboardShortcut(.cancelAction)
                .help("Закрыть поиск (Esc)")
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.borderless)
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(maxWidth: 520)
        .glassBackground(in: .capsule)
    }
}

/// Copy button whose icon turns into a checkmark for a moment after copying. `copied` is shared with the caller, so a
/// context-menu copy shows the same feedback.
struct CopyButton: View {
    let title: LocalizedStringKey
    @Binding var copied: Bool
    let copy: () -> Void

    var body: some View {
        Button(title, systemImage: copied ? "checkmark" : "doc.on.doc") {
            copy()
            copied = true
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.borderless)
        .contentTransition(.symbolEffect(.replace))
        .help(copied ? Text("Скопировано") : Text(title))
        .task(id: copied) {
            guard copied else { return }
            AccessibilityNotification.Announcement(String(localized: "Скопировано")).post()
            try? await Task.sleep(for: .seconds(1.2))
            copied = false
        }
    }
}

extension Speaker {
    /// Stable per-speaker color: "Я" is blue, the first remote speakers take the palette, the rest step around the
    /// hue circle by the golden angle, so a call with 9+ speakers doesn't repeat a colour.
    var tint: Color {
        switch self {
        case .me: .blue
        case .others: .gray
        case .remote(let n) where n < Self.palette.count: Self.palette[n]
        case .remote(let n):
            Color(hue: (Double(n - Self.palette.count) * 0.381_966 + 0.05).truncatingRemainder(dividingBy: 1),
                  saturation: 0.6, brightness: 0.75)
        }
    }

    private static let palette: [Color] = [.orange, .green, .purple, .pink, .teal, .indigo, .brown, .mint]
}

#if DEBUG
#Preview("Карточка звонка") {
    @Previewable @State var call = CallSamples.planning
    CallDetailView(
        call: call, jumpTo: nil,
        library: CallLibrary(transcripts: [call], hits: [], search: { _ in },
                             load: { [call] _ in call }, save: { call = $0 }, delete: { _ in }),
        onDelete: {}, onError: { _, _ in })
        .frame(width: 760, height: 720)
}

#Preview("Длинный звонок (2 ч)") {
    let call = CallSamples.long
    NavigationStack {
        CallDetailView(
            call: call, jumpTo: 3600,
            library: CallLibrary(transcripts: [call], hits: [], search: { _ in },
                                 load: { _ in call }, save: { _ in }, delete: { _ in }),
            onDelete: {}, onError: { _, _ in })
    }
    .frame(width: 760, height: 720)
}
#endif
