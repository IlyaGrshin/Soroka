import SorokaDelivery
import SwiftUI

#if DEBUG
/// Language selection with sizes, download progress and errors: developer settings → Модели (not localized;
/// onboarding uses `LanguageTilesSection`, Settings its cells).
struct LanguagePacksSection: View {
    @Environment(AppModel.self) private var model
    /// `ModelDelivery.shared`; previews pass `ModelDelivery.preview(…)`.
    var delivery = ModelDelivery.shared
    /// Settings shows installed state, updates, an explicit Apply for removals and a bar per pack.
    var showsManagement = false

    var body: some View {
        Section {
            ForEach(delivery.languagePacks) { pack in
                LanguageRow(pack: pack, delivery: delivery, showsProgress: showsManagement)
            }
            ForEach(delivery.requiredPacks) { pack in
                RequiredPackRow(pack: pack, delivery: delivery, showsProgress: showsManagement)
            }
        } header: {
            Text(verbatim: "Языки распознавания")
        } footer: {
            Text(verbatim: "Модели пауз в речи, конца фразы и собеседников устанавливаются всегда. Без английского пакета английские субтитры и звонки распознаёт встроенная модель macOS: качество ниже, зато ничего не нужно скачивать.")
        }

        Section {
            summary
            controls
            if showsManagement { PackUpdateStatusRow(delivery: delivery) }
            if let notice = delivery.notice, delivery.isRunning {
                Label(notice, systemImage: "arrow.clockwise").foregroundStyle(.secondary)
            }
            if case .failed(let message) = delivery.activity {
                ErrorRow(message: message) { delivery.apply() }
            } else if let message = delivery.manifestState.failureText, !delivery.isRunning {
                ErrorRow(message: message) { Task { await delivery.refresh(force: true) } }
            }
        }
        .task { await delivery.refresh() }
        .onChange(of: delivery.installed) { model.refreshSetup() }
    }

    private var plan: InstallPlan? { delivery.plan(delivery.selection) }

    @ViewBuilder private var summary: some View {
        let download = delivery.estimatedDownload(delivery.selection)
        LabeledContent("Скачать" as String) {
            HStack(spacing: 6) {
                if delivery.manifestState == .loading { ProgressView().controlSize(.small) }
                Text(verbatim: download == 0 ? "ничего" : approx(download)).numericValue(download)
            }
        }
        LabeledContent("Займёт на диске" as String) {
            Text(approx(delivery.totalSize(delivery.selection))).numericValue(delivery.totalSize(delivery.selection))
        }
        if let free = delivery.freeBytes {
            LabeledContent("Свободно" as String) { Text(free.fileSize).numericValue(free.fileSize).foregroundStyle(.secondary) }
        }
    }

    @ViewBuilder private var controls: some View {
        HStack {
            switch delivery.activity {
            case .running:
                Button("Пауза" as String, systemImage: "pause.fill") { delivery.pause() }
                Button("Отменить" as String, role: .cancel) { delivery.cancel() }
            case .paused:
                Button("Продолжить" as String, systemImage: "play.fill") { delivery.apply() }
                    .buttonStyle(.borderedProminent)
                Button("Отменить" as String, role: .cancel) { delivery.cancel() }
            case .idle, .failed:
                let plan = plan
                let removalsOnly = plan.map { $0.steps.isEmpty && !$0.removals.isEmpty } ?? false
                let title = removalsOnly ? "Применить" : delivery.updates.isEmpty || !showsManagement ? "Скачать" : "Обновить"
                Button(title, systemImage: removalsOnly ? "checkmark" : "arrow.down.circle") {
                    delivery.apply()
                }
                .buttonStyle(.borderedProminent)
                .disabled(delivery.selection.isEmpty || delivery.unavailableReason != nil
                          || (plan?.isEmpty ?? (delivery.manifestState == .loading)))
                if showsManagement {
                    Button("Проверить обновления" as String, systemImage: "arrow.clockwise") {
                        Task { await delivery.refresh(force: true) }
                    }
                    .disabled(delivery.manifestState == .loading)
                }
            }
            Spacer()
            if delivery.selection.isEmpty {
                Text(verbatim: "Выберите хотя бы один язык").foregroundStyle(.secondary)
            } else if let plan, plan.isEmpty, delivery.activity == .idle {
                SetupStatusLabel(state: .done, text: "Всё установлено")
            }
        }
    }

    private func approx(_ bytes: Int64) -> String { (delivery.sizesAreExact ? "" : "≈\u{00A0}") + bytes.fileSize }
}

/// A language checkbox with its size, state and progress.
private struct LanguageRow: View {
    let pack: PackSpec
    let delivery: ModelDelivery
    let showsProgress: Bool

    var body: some View {
        let selected = Binding {
            !Set(pack.languages).isDisjoint(with: delivery.selection)
        } set: { on in
            if on { delivery.selection.formUnion(pack.languages) } else { delivery.selection.subtract(pack.languages) }
        }
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Toggle(isOn: selected) {
                    Text(pack.localizedTitle())
                    Text(pack.localizedDetail())
                }
                .toggleStyle(.checkbox)
                .disabled(delivery.isRunning)
                Spacer(minLength: 12)
                PackStatus(id: pack.id, delivery: delivery)
            }
            if showsProgress { PackProgress(id: pack.id, delivery: delivery) }
        }
    }
}

/// Always-installed pack (VAD, end of turn, speakers).
private struct RequiredPackRow: View {
    let pack: PackSpec
    let delivery: ModelDelivery
    let showsProgress: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            LabeledContent {
                PackStatus(id: pack.id, delivery: delivery)
            } label: {
                Label {
                    Text(pack.localizedTitle())
                    Text(verbatim: "\(pack.localizedDetail()). Устанавливается всегда")
                } icon: {
                    Image(systemName: "checkmark.square.fill").foregroundStyle(.tint)
                }
            }
            if showsProgress { PackProgress(id: pack.id, delivery: delivery) }
        }
    }
}

private struct PackProgress: View {
    let id: String
    let delivery: ModelDelivery

    var body: some View {
        if let stage = delivery.stages[id], stage != .installed {
            let progress = delivery.progress[id]
            VStack(alignment: .leading, spacing: 2) {
                if stage == .extracting {
                    ProgressView().progressViewStyle(.linear)
                    Text(verbatim: "Распаковка и проверка…").font(.caption).foregroundStyle(.secondary)
                } else {
                    ProgressView(value: progress?.fraction ?? 0).progressViewStyle(.linear)
                    Text(detail(progress, waiting: stage == .waiting)).font(.caption).foregroundStyle(.secondary)
                        .numericValue(progress.flatMap(\.eta).map { Int($0.rounded(.up)) }, countsDown: true)
                }
            }
            .padding(.leading, 20)
        }
    }

    private func detail(_ progress: DownloadProgress?, waiting: Bool) -> String {
        // No size yet (the archive's headers have not arrived): «0 bytes of 0 bytes» says nothing.
        guard let progress, progress.totalBytes > 0 else {
            return waiting ? "В очереди" : "Подключение…"
        }
        var parts = ["\(progress.receivedBytes.fileSize) из \(progress.totalBytes.fileSize)"]
        if delivery.activity == .paused { parts.append("пауза") }
        if progress.bytesPerSecond > 0, delivery.isRunning {
            parts.append("\(Int64(progress.bytesPerSecond).fileSize)/с")
            if let eta = progress.eta {
                let left = Duration.seconds(eta.rounded(.up)).formatted(
                    .units(allowed: [.days, .hours, .minutes, .seconds], width: .abbreviated, maximumUnitCount: 2)).nonBreaking
                parts.append("осталось \(left)")
            }
        }
        return parts.joined(separator: " · ")
    }
}
#endif

private struct PackStatus: View {
    let id: String
    let delivery: ModelDelivery
    /// In a language cell: the mark and the size, without the word.
    var compact = false
    /// A compact status next to a second line that already names the size: the mark alone.
    var showsSize = true

    var body: some View {
        let size = (delivery.sizesAreExact ? "" : "≈\u{00A0}") + delivery.installedSize(id).fileSize
        Group {
            switch delivery.stages[id] {
            case .downloading?, .waiting?, .extracting?:
                Text(verbatim: showsSize ? size : "")
            default:
                if delivery.updateAvailable(id) {
                    Label {
                        if compact {
                            Text(verbatim: showsSize ? size : "").accessibilityLabel(Text("Есть обновление · \(size)"))
                        } else {
                            Text("Есть обновление · \(size)")
                        }
                    } icon: {
                        Image(systemName: "arrow.down.circle").accessibilityHidden(true)
                    }
                    .foregroundStyle(.tint)
                } else if delivery.isInstalled(id) {
                    Label {
                        Group {
                            if compact {
                                Text(verbatim: showsSize ? size : "").accessibilityLabel(Text("Установлен · \(size)"))
                            } else {
                                Text("Установлен · \(size)")
                            }
                        }
                        .foregroundStyle(.green)
                    } icon: {
                        Image(systemName: "checkmark.circle.fill")
                            .symbolRenderingMode(.palette)
                            .foregroundStyle(.white, .green) // white check on a green disc
                    }
                } else {
                    Text(verbatim: showsSize ? size : "").foregroundStyle(.secondary)
                }
            }
        }
        .numericValue(size)
        .labelStyle(.titleAndIcon)
    }
}

private struct ErrorRow: View {
    let message: String
    let retry: () -> Void

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            SetupStatusLabel(state: .missing, text: message)
                .fixedSize(horizontal: false, vertical: true)
            Spacer()
            Button("Повторить", action: retry)
        }
    }
}

// MARK: - Onboarding

/// Onboarding «Языки»: a cell per language with its flag (multi-select, Setup Assistant style), one status line (what the
/// selection downloads, all installed, or an error with a retry) and the running setup in one line. «Продолжить»
/// starts the download (`startIfNeeded`); it goes on in the background during the next steps.
struct LanguageTilesSection: View {
    @Environment(AppModel.self) private var model
    @Environment(\.choiceCellMetrics) private var metrics
    var delivery = ModelDelivery.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            ChoiceCellGroup {
                // The page doesn't scroll (`OnboardingView`), the list does: the half-visible row says there is more.
                ScrollView {
                    VStack(spacing: 0) {
                        ForEach(Array(delivery.languageChoices.enumerated()), id: \.element.id) { index, choice in
                            if index > 0 { Divider().padding(.leading, 12) }
                            cell(choice)
                        }
                    }
                }
                .frame(height: metrics.twoLineHeight * 2.5)
            }
            status
            SetupStatusLine()
        }
        .font(OnboardingFont.text)
        .task { await delivery.refresh() }
        .onChange(of: delivery.installed) { model.refreshSetup() }
    }

    private func cell(_ choice: ModelDelivery.LanguageChoice) -> some View {
        ChoiceCell(leading: Self.flag(choice.id), title: Self.endonym(choice.id), subtitle: Self.quality(choice, delivery),
                   selected: delivery.selection.contains(choice.id)) {
            delivery.toggle(choice)
        } detail: {
            PackStatus(id: choice.pack.id, delivery: delivery, compact: true, showsSize: Self.quality(choice, delivery) == nil).fixedSize()
        }
        .disabled(delivery.isRunning)
    }

    /// Flag emoji in front of the language name.
    static func flag(_ code: String) -> String? {
        switch ModelDelivery.language(of: code) {
        case "ru": "🇷🇺"
        case "en": "🇺🇸"
        case "uk": "🇺🇦"
        case "de": "🇩🇪"
        case "fr": "🇫🇷"
        case "es": "🇪🇸"
        case "it": "🇮🇹"
        case "pt": "🇵🇹"
        default: nil
        }
    }

    /// One state at a time: nothing chosen, the retry notice while running, all installed, an error with a retry,
    /// or what «Продолжить» will download.
    @ViewBuilder private var status: some View {
        let download = delivery.estimatedDownload(delivery.selection)
        if delivery.selection.isEmpty {
            Text("Выберите хотя бы один язык").onboardingSecondary()
        } else if delivery.isRunning {
            if let notice = delivery.notice {
                Label(notice, systemImage: "arrow.clockwise").onboardingSecondary()
            }
        } else if delivery.plan(delivery.selection)?.steps.isEmpty ?? (download == 0) {
            SetupStatusLabel(state: .done, localized: "Всё установлено")
        } else if case .failed(let message) = delivery.activity {
            ErrorRow(message: message) { delivery.apply() }
        } else if let message = delivery.manifestState.failureText {
            ErrorRow(message: message) { Task { await delivery.refresh(force: true) } }
        } else {
            downloadLine(download)
        }
    }

    private func downloadLine(_ download: Int64) -> some View {
        let size = (delivery.sizesAreExact ? "" : "≈\u{00A0}") + download.fileSize
        let line: LocalizedStringKey = Features.calls ? "Скачается \(size) вместе с моделями пауз в речи и собеседников."
            : "Скачается \(size) вместе с моделями пауз в речи."
        return Text(line)
            .onboardingSecondary()
            .fixedSize(horizontal: false, vertical: true)
    }

    /// A cell's second line, only when a language has two models to choose from: what the model's size means, and the size.
    static func quality(_ choice: ModelDelivery.LanguageChoice, _ delivery: ModelDelivery) -> String? {
        let language = ModelDelivery.language(of: choice.id)
        guard delivery.languageChoices.count(where: { ModelDelivery.language(of: $0.id) == language }) > 1 else { return nil }
        let size = delivery.installedSize(choice.pack.id).fileSize
        return choice.id == ModelDelivery.compactCode(language)
            ? String(localized: "Маленькая модель, чуть хуже (\(size))", comment: "Language cell: the small recognition model; the argument is its size")
            : String(localized: "Большая модель, точнее (\(size))", comment: "Language cell: the large recognition model; the argument is its size")
    }

    /// The language in its own name: «Русский», «English».
    static func endonym(_ code: String) -> String {
        let code = ModelDelivery.language(of: code)
        let locale = Locale(identifier: code)
        return locale.localizedString(forLanguageCode: code)?.capitalized(with: locale) ?? code
    }

    /// «Продолжить» on «Языки»: downloads what the selection is missing. Nothing when the selection is empty or
    /// installed, a run is going or paused (from the menu), or the plan would only remove packs. Never removes: unticking
    /// an installed language here (onboarding, the simple settings) keeps it on disk.
    static func startIfNeeded(_ delivery: ModelDelivery = .shared) {
        guard !delivery.selection.isEmpty, delivery.unavailableReason == nil else { return }
        switch delivery.activity {
        case .running, .paused: return
        case .idle, .failed: break
        }
        if let plan = delivery.plan(delivery.selection), plan.steps.isEmpty { return }
        delivery.apply(keepInstalled: true)
    }
}

#if DEBUG
#Preview("Языки") {
    Form { LanguagePacksSection(showsManagement: true) }
        .formStyle(.grouped)
        .frame(width: 560, height: 520)
        .environment(AppModel(autoStart: false))
}
#endif
