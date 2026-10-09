import SorokaDelivery
import SwiftUI

/// Language selection with sizes, download progress and errors: Settings → Модели (onboarding uses
/// `LanguageTilesSection`).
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
            Text("Языки распознавания")
        } footer: {
            Text("Модели пауз в речи, конца фразы и собеседников устанавливаются всегда. Без английского пакета английские субтитры и звонки распознаёт встроенная модель macOS: качество ниже, зато ничего не нужно скачивать.")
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
        LabeledContent("Скачать") {
            HStack(spacing: 6) {
                if delivery.manifestState == .loading { ProgressView().controlSize(.small) }
                Text(download == 0 ? String(localized: "ничего", comment: "Nothing to download") : approx(download)).numericValue(download)
            }
        }
        LabeledContent("Займёт на диске") {
            Text(approx(delivery.totalSize(delivery.selection))).numericValue(delivery.totalSize(delivery.selection))
        }
        if let free = delivery.freeBytes {
            LabeledContent("Свободно") { Text(free.fileSize).numericValue(free.fileSize).foregroundStyle(.secondary) }
        }
    }

    @ViewBuilder private var controls: some View {
        HStack {
            switch delivery.activity {
            case .running:
                Button("Пауза", systemImage: "pause.fill") { delivery.pause() }
                Button("Отменить", role: .cancel) { delivery.cancel() }
            case .paused:
                Button("Продолжить", systemImage: "play.fill") { delivery.apply() }
                    .buttonStyle(.borderedProminent)
                Button("Отменить", role: .cancel) { delivery.cancel() }
            case .idle, .failed:
                let plan = plan
                let removalsOnly = plan.map { $0.steps.isEmpty && !$0.removals.isEmpty } ?? false
                let title: LocalizedStringKey = removalsOnly ? "Применить" : delivery.updates.isEmpty || !showsManagement ? "Скачать" : "Обновить"
                Button(title, systemImage: removalsOnly ? "checkmark" : "arrow.down.circle") {
                    delivery.apply()
                }
                .buttonStyle(.borderedProminent)
                .disabled(delivery.selection.isEmpty || delivery.unavailableReason != nil
                          || (plan?.isEmpty ?? (delivery.manifestState == .loading)))
                if showsManagement {
                    Button("Проверить обновления", systemImage: "arrow.clockwise") {
                        Task { await delivery.refresh(force: true) }
                    }
                    .disabled(delivery.manifestState == .loading)
                }
            }
            Spacer()
            if delivery.selection.isEmpty {
                Text("Выберите хотя бы один язык").foregroundStyle(.secondary)
            } else if let plan, plan.isEmpty, delivery.activity == .idle {
                SetupStatusLabel(state: .done, localized: "Всё установлено")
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
                    Text("\(pack.localizedDetail()). Устанавливается всегда")
                } icon: {
                    Image(systemName: "checkmark.square.fill").foregroundStyle(.tint)
                }
            }
            if showsProgress { PackProgress(id: pack.id, delivery: delivery) }
        }
    }
}

private struct PackStatus: View {
    let id: String
    let delivery: ModelDelivery

    var body: some View {
        let size = (delivery.sizesAreExact ? "" : "≈\u{00A0}") + delivery.installedSize(id).fileSize
        Group {
            switch delivery.stages[id] {
            case .downloading?, .waiting?, .extracting?:
                Text(size)
            default:
                if delivery.updateAvailable(id) {
                    Label("Есть обновление · \(size)", systemImage: "arrow.down.circle").foregroundStyle(.tint)
                } else if delivery.isDevelopmentInstall(id) {
                    Label("Модели разработки", systemImage: "hammer").foregroundStyle(.secondary)
                } else if delivery.isInstalled(id) {
                    Label("Установлен · \(size)", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                } else {
                    Text(size).foregroundStyle(.secondary)
                }
            }
        }
        .numericValue(size)
        .labelStyle(.titleAndIcon)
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
                    Text("Распаковка и проверка…").font(.caption).foregroundStyle(.secondary)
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
            return waiting ? String(localized: "В очереди", comment: "Model preparation state") : String(localized: "Подключение…", comment: "Download state")
        }
        var parts = [String(localized: "\(progress.receivedBytes.fileSize) из \(progress.totalBytes.fileSize)", comment: "Downloaded of total, e.g. «12 MB of 80 MB»")]
        if delivery.activity == .paused { parts.append(String(localized: "пауза", comment: "Download state")) }
        if progress.bytesPerSecond > 0, delivery.isRunning {
            parts.append(String(localized: "\(Int64(progress.bytesPerSecond).fileSize)/с", comment: "Download speed, e.g. «5 MB/s»"))
            if let eta = progress.eta {
                let left = Duration.seconds(eta.rounded(.up)).formatted(
                    .units(allowed: [.days, .hours, .minutes, .seconds], width: .abbreviated, maximumUnitCount: 2)).nonBreaking
                parts.append(String(localized: "осталось \(left)", comment: "Time left, e.g. «≈ 40 s left»"))
            }
        }
        return parts.joined(separator: " · ")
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

/// Onboarding «Языки»: a large tile per language (multi-select, Setup Assistant style), one status line (what the
/// selection downloads, all installed, or an error with a retry) and the running setup in one line. «Продолжить»
/// starts the download (`startIfNeeded`); it goes on in the background during the next steps.
struct LanguageTilesSection: View {
    @Environment(AppModel.self) private var model
    var delivery = ModelDelivery.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: ChoiceTileMetrics.gap) {
                ForEach(delivery.languagePacks) { pack in // 2 × 204 + 9 = 417 of the 450 pt column
                    tile(pack)
                }
            }
            status
            SetupStatusLine()
        }
        .font(.callout)
        .task { await delivery.refresh() }
        .onChange(of: delivery.installed) { model.refreshSetup() }
    }

    private func tile(_ pack: PackSpec) -> some View {
        let selected = !Set(pack.languages).isDisjoint(with: delivery.selection)
        let code = pack.languages.first ?? pack.id
        // Lower than the 204×160 appearance tile so the page fits above the tray without scrolling.
        return ChoiceTile(title: Self.endonym(code), selected: selected, showsCheckbox: true, size: CGSize(width: 220, height: 112)) {
            if selected { delivery.selection.subtract(pack.languages) } else { delivery.selection.formUnion(pack.languages) }
        } art: {
            // A greeting in the language itself (not translated).
            Text(verbatim: code == "ru" ? "Привет" : "Hello")
                .font(.system(size: 34, weight: .semibold))
                .foregroundStyle(.primary.opacity(0.8))
        } detail: {
            PackStatus(id: pack.id, delivery: delivery)
        }
        .disabled(delivery.isRunning)
    }

    /// One state at a time: nothing chosen, the retry notice while running, all installed, an error with a retry,
    /// or what «Продолжить» will download.
    @ViewBuilder private var status: some View {
        let download = delivery.estimatedDownload(delivery.selection)
        if delivery.selection.isEmpty {
            Text("Выберите хотя бы один язык").foregroundStyle(.secondary)
        } else if delivery.isRunning {
            if let notice = delivery.notice {
                Label(notice, systemImage: "arrow.clockwise").foregroundStyle(.secondary)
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
        return Text("Скачается \(size) вместе с моделями пауз в речи и собеседников.")
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// The language in its own name: «Русский», «English».
    static func endonym(_ code: String) -> String {
        let locale = Locale(identifier: code)
        return locale.localizedString(forLanguageCode: code)?.capitalized(with: locale) ?? code
    }

    /// «Продолжить» on «Языки»: downloads what the selection is missing. Nothing when the selection is empty or
    /// installed, a run is going or paused (from the menu), or the plan would only remove packs (unticking an
    /// installed language here should not delete it on the way to the next step).
    static func startIfNeeded(_ delivery: ModelDelivery = .shared) {
        guard !delivery.selection.isEmpty, delivery.unavailableReason == nil else { return }
        switch delivery.activity {
        case .running, .paused: return
        case .idle, .failed: break
        }
        if let plan = delivery.plan(delivery.selection), plan.steps.isEmpty { return }
        delivery.apply()
    }
}

#Preview("Языки") {
    Form { LanguagePacksSection(showsManagement: true) }
        .formStyle(.grouped)
        .frame(width: 560, height: 520)
        .environment(AppModel(autoStart: false))
}
