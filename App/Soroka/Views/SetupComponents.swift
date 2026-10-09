import AppKit
import SorokaInput
import SwiftUI

/// Granted / missing / optional status, shown in onboarding and Settings.
enum SetupState {
    case done, missing, optional, unknown

    var symbol: String {
        switch self {
        case .done: "checkmark.circle.fill"
        case .missing: "exclamationmark.circle.fill"
        case .optional: "circle.dashed"
        case .unknown: "questionmark.circle"
        }
    }

    var color: Color {
        switch self {
        case .done: .green
        case .missing: .orange
        case .optional, .unknown: .secondary
        }
    }
}

struct SetupStatusLabel: View {
    let state: SetupState
    let text: String
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// `text` is shown as is: pass an already localized string.
    init(state: SetupState, text: String) {
        self.state = state
        self.text = text
    }

    init(state: SetupState, localized: LocalizedStringResource) {
        self.init(state: state, text: String(localized: localized))
    }

    var body: some View {
        Label {
            Text(text)
        } icon: {
            // Filled states in two layers: a white glyph on the colored disc (palette), as in System Settings. The
            // outline symbols (optional, unknown) stay one color.
            Image(systemName: state.symbol)
                .symbolRenderingMode(state.symbol.hasSuffix(".fill") ? .palette : .monochrome)
                .foregroundStyle(state.symbol.hasSuffix(".fill") ? AnyShapeStyle(.white) : AnyShapeStyle(state.color), state.color)
                // A permission granted in System Settings: the checkmark lands with a small bounce.
                .symbolEffect(.bounce, value: !reduceMotion && state == .done)
        }
        .contentTransition(.symbolEffect(.replace))
        .animation(reduceMotion ? .easeOut(duration: 0.2) : .smooth(duration: 0.3), value: state)
    }
}

/// Setup Assistant «Оформление» tiles (MBAppearanceViewController): 204×160, 9 pt apart, 13 pt caption 7 pt below.
enum ChoiceTileMetrics {
    static let size = CGSize(width: 204, height: 160)
    static let gap: CGFloat = 9
    static let captionGap: CGFloat = 7
    static let cornerRadius: CGFloat = 10
}

/// Cells of a grouped list, as in Setup Assistant's option lists: rounded background, hairline dividers between
/// cells (put `Divider().padding(.leading, 12)` between them).
struct ChoiceCellGroup<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        VStack(spacing: 0) { content }
            .background(Color.primary.opacity(0.05), in: .rect(cornerRadius: ChoiceTileMetrics.cornerRadius))
            .overlay(RoundedRectangle(cornerRadius: ChoiceTileMetrics.cornerRadius).strokeBorder(Color.primary.opacity(0.1)))
    }
}

/// One selectable cell: optional leading emoji, title, trailing detail and a checkmark that draws itself in
/// (macOS 26 Draw On; scale and fade before 26).
struct ChoiceCell<Detail: View>: View {
    var leading: String?
    let title: String
    let selected: Bool
    let action: () -> Void
    @ViewBuilder var detail: Detail
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                if let leading { Text(verbatim: leading).font(.system(size: 15)) }
                Text(title).font(OnboardingFont.text)
                Spacer(minLength: 8)
                detail.font(OnboardingFont.detail) // the detail sets its own color (green «Установлен», grey size)
                ZStack {
                    if selected { checkmark }
                }
                .frame(width: 16)
            }
            .padding(.horizontal, 12)
            .frame(height: 36)
            .contentShape(.rect)
            .opacity(isEnabled ? 1 : 0.6)
        }
        .buttonStyle(.plain)
        .animation(.smooth(duration: 0.15), value: selected)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    @ViewBuilder private var checkmark: some View {
        let mark = Image(systemName: "checkmark")
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(.tint)
        if #available(macOS 26, *) {
            mark.transition(.symbolEffect(.drawOn, options: .speed(2)))
        } else {
            mark.transition(.scale(scale: 0.5).combined(with: .opacity))
        }
    }
}

extension ChoiceCell where Detail == EmptyView {
    init(leading: String? = nil, title: String, selected: Bool, action: @escaping () -> Void) {
        self.init(leading: leading, title: title, selected: selected, action: action) { EmptyView() }
    }
}

/// A large picture tile with a caption, as in Setup Assistant. Selection is an accent ring around the tile that
/// fades in; multi-select tiles also show a checkbox in the corner.
struct ChoiceTile<Art: View, Detail: View>: View {
    let title: String
    let selected: Bool
    var showsCheckbox = false
    var size = ChoiceTileMetrics.size
    let action: () -> Void
    @ViewBuilder var art: Art
    @ViewBuilder var detail: Detail
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: ChoiceTileMetrics.cornerRadius, style: .continuous)
        Button(action: action) {
            VStack(spacing: ChoiceTileMetrics.captionGap) {
                art
                    .frame(width: size.width, height: size.height)
                    .background(Color.primary.opacity(0.05), in: shape)
                    .overlay(alignment: .topTrailing) {
                        if showsCheckbox {
                            Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                .contentTransition(.symbolEffect(.replace))
                                .font(.system(size: 18))
                                .foregroundStyle(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.tertiary))
                                .padding(8)
                                .accessibilityHidden(true) // the tile carries the selected trait
                        }
                    }
                    // The ring hugs the tile from outside and takes no layout space (3 pt of the 9 pt gap).
                    .padding(3)
                    .overlay {
                        RoundedRectangle(cornerRadius: ChoiceTileMetrics.cornerRadius + 3, style: .continuous)
                            .strokeBorder(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.clear), lineWidth: 3)
                    }
                    .animation(.smooth(duration: 0.2), value: selected)
                    .padding(-3)
                VStack(spacing: 1) {
                    Text(title).font(OnboardingFont.text)
                    detail.font(OnboardingFont.detail).foregroundStyle(.secondary)
                }
                .multilineTextAlignment(.center)
                .frame(width: size.width)
            }
            .contentShape(.rect)
            .opacity(isEnabled ? 1 : 0.6)
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

extension ChoiceTile where Detail == EmptyView {
    init(title: String, selected: Bool, showsCheckbox: Bool = false, size: CGSize = ChoiceTileMetrics.size,
         action: @escaping () -> Void, @ViewBuilder art: () -> Art) {
        self.init(title: title, selected: selected, showsCheckbox: showsCheckbox, size: size, action: action,
                  art: art, detail: { EmptyView() })
    }
}

/// A key cap for the dictation key tiles: the symbol large, the key's name small under it.
struct KeyCapArt: View {
    /// SF Symbol of the key: globe, option, command.
    let symbol: String
    let name: String
    /// The chosen key is a real cap; the others are just its outline.
    var solid = true

    /// A Magic Keyboard key: light cap with a soft top highlight, a darker lower lip and a drop shadow; the symbol in
    /// one corner and the name in the other, as printed on the key. Not chosen: an outline skeleton of the same key.
    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 9, style: .continuous)
        let wide = name.count > 3
        let travel: CGFloat = 3
        ZStack(alignment: .top) {
            // Lower lip: the key's side, revealed as the cap rises off the outline.
            shape.fill(Color(white: 0.70))
                .offset(y: travel)
                .opacity(solid ? 1 : 0)
            ZStack {
                shape.fill(LinearGradient(colors: [Color(white: 1.0), Color(white: 0.93)], startPoint: .top, endPoint: .bottom))
                    .opacity(solid ? 1 : 0)
                shape.strokeBorder(Color.primary.opacity(0.45), lineWidth: 1.5)
                    .opacity(solid ? 0 : 1)
                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        Spacer(minLength: 0)
                        Image(systemName: symbol).font(.system(size: 14, weight: .regular))
                    }
                    Spacer(minLength: 0)
                    Text(verbatim: name).font(.system(size: 10, weight: .medium))
                }
                .foregroundStyle(solid ? AnyShapeStyle(Color(white: 0.30)) : AnyShapeStyle(Color.primary.opacity(0.6)))
                .padding(.horizontal, 8)
                .padding(.vertical, 7)
            }
            // Rising: the cap lies flat on its outline (down by the key travel, a touch smaller) and lifts as it fills.
            .scaleEffect(solid ? 1 : 0.97)
            .offset(y: solid ? 0 : travel)
        }
        .frame(width: wide ? 76 : 60, height: 56)
        .padding(.bottom, travel)
        .compositingGroup()
        .shadow(color: .black.opacity(solid ? 0.32 : 0), radius: solid ? 4 : 0, y: solid ? 4 : 0)
        .accessibilityHidden(true)
    }
}

/// The dictation key picker and, for Fn, its Input Monitoring permission and the 🌐 key setting.
/// Shared by onboarding and Settings → Диктовка.
struct DictationKeySections: View {
    @Environment(AppModel.self) private var model
    @Binding var fnKeyConfirmed: Bool

    var body: some View {
        @Bindable var model = model
        Section {
            Picker("Клавиша диктовки", selection: $model.dictationKey) {
                ForEach(DictationKey.allCases) { Text($0.title).tag($0) }
            }
            let key = model.dictationKey.name.prefix(1).uppercased() + model.dictationKey.name.dropFirst()
            LabeledContent("Удерживайте \(model.dictationKey.name)",
                           value: String(localized: "диктовка", comment: "What holding the dictation key does"))
            LabeledContent(String(localized: "\(key) + другая клавиша", comment: "Dictation key chord, e.g. «Fn + another key»"),
                           value: String(localized: "отмена", comment: "What the dictation key chord does"))
        } header: {
            Text("Клавиша")
        } footer: {
            Text(model.dictationKey.detail)
        }
        if model.dictationKey.needsInputMonitoring {
            Section {
                LabeledContent("Мониторинг ввода") {
                    SetupStatusLabel(state: model.inputMonitoringGranted ? .done : .missing,
                                     localized: model.inputMonitoringGranted ? "Разрешено" : "Не разрешено")
                }
                if !model.inputMonitoringGranted {
                    Button("Разрешить…") { model.requestInputMonitoring() }
                    Button("Открыть Системные настройки") { SystemSettingsPane.inputMonitoring.open() }
                }
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    Text(PermissionCopy.inputMonitoring)
                    if !model.inputMonitoringGranted {
                        HStack {
                            Text("Если вы включили Soroka в списке, а статус не изменился, перезапустите Soroka.")
                            Spacer()
                            Button("Перезапустить") { model.relaunch() }.controlSize(.small)
                        }
                    }
                }
            }
            Section {
                LabeledContent("Нажатие клавиши 🌐") {
                    SetupStatusLabel(state: model.fnKeyDoesNothing ? .done : .missing,
                                     localized: model.fnKeyDoesNothing ? "Действие не требуется" : "Нужно «действие не требуется»")
                }
                if !model.fnKeyDoesNothing {
                    Button("Открыть настройки клавиатуры") { SystemSettingsPane.keyboard.open() }
                    // macOS 27 drops the preference key for "Do Nothing", so it can't always be read back.
                    if Permissions.fnKeyUsage == nil {
                        Button("«Действие не требуется» уже выбрано") { fnKeyConfirmed = true; model.refreshSetup() }
                    }
                }
            } footer: {
                Text("Иначе при удержании Fn macOS откроет эмодзи, сменит язык или включит свою диктовку. Откройте **Клавиатура** и в пункте «Нажатие клавиши 🌐» (или «Нажатие клавиши Fn») выберите «действие не требуется».")
            }
        }
    }
}

/// Installed model packs with their sizes (computed off the main thread) and an empty state.
struct ModelPacksSection: View {
    @State private var packs = ModelPack.all()
    @State private var sizes: [String: Int64] = [:]
    var showsMissing = true
    /// Change to re-scan the models folder.
    var refreshID = 0

    var body: some View {
        let installed = packs.filter(\.isInstalled)
        Section {
            if installed.isEmpty {
                ContentUnavailableView {
                    Label("Модели не установлены", systemImage: "shippingbox")
                } description: {
                    Text("Выберите языки выше и нажмите «Скачать». Для разработки установите модели из Tools/convert командой `zsh Tools/install_dev_models.sh`.")
                }
            }
            ForEach(showsMissing ? packs : installed) { pack in
                LabeledContent {
                    if pack.isInstalled {
                        if let size = sizes[pack.id] {
                            Text(size.fileSize).numericValue(size.fileSize)
                        } else {
                            ProgressView().controlSize(.small)
                        }
                    } else {
                        Text("не установлена").foregroundStyle(.tertiary)
                    }
                } label: {
                    Label {
                        Text(pack.name)
                        Text(pack.purpose)
                    } icon: {
                        Image(systemName: pack.isInstalled ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(pack.isInstalled ? .green : .secondary)
                    }
                }
            }
        } header: {
            Text("Файлы моделей")
        } footer: {
            if !installed.isEmpty {
                let total = installed.compactMap { sizes[$0.id] }.reduce(0, +)
                Text(total > 0 ? "Установлено \(installed.count) из \(packs.count), всего \(total.fileSize)."
                     : "Установлено \(installed.count) из \(packs.count).")
                    .numericValue(total.fileSize + "\(installed.count)")
            }
        }
        .task(id: refreshID) {
            packs = ModelPack.all()
            await measure()
        }
        .onChange(of: ModelDelivery.shared.installed) {
            packs = ModelPack.all()
            Task { await measure() }
        }
    }

    private func measure() async {
        let packs = packs
        let measured = await Task.detached(priority: .utility) {
            Dictionary(uniqueKeysWithValues: packs.filter(\.isInstalled).map { ($0.id, $0.sizeOnDisk()) })
        }.value
        sizes = measured
    }
}

/// Models folder with a Finder button.
struct ModelsLocationRow: View {
    var body: some View {
        LabeledContent("Папка") {
            Text(ModelLocator.modelsDirectory.path(percentEncoded: false))
                .lineLimit(1).truncationMode(.middle)
                .textSelection(.enabled)
                .foregroundStyle(.secondary)
        }
        Button("Показать в Finder", systemImage: "folder") { Finder.reveal(ModelLocator.modelsDirectory) }
    }
}

enum Finder {
    /// Opens `url` in Finder, creating it first if needed so the button always does something.
    @MainActor static func reveal(_ url: URL) {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }
}

#Preview("Модели") {
    Form { ModelPacksSection(); Section { ModelsLocationRow() } }
        .formStyle(.grouped)
        .frame(width: 560, height: 520)
}
