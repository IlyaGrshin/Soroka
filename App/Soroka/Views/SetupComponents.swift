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
    @ReduceMotion private var reduceMotion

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

/// Height and side inset of the cells in a `ChoiceCellGroup`: the onboarding's compact lists by default; Settings
/// sets roomier ones for its rows too.
struct ChoiceCellMetrics: Sendable {
    var height: CGFloat = 36
    var inset: CGFloat = 12
    /// A cell with a second line.
    var twoLineHeight: CGFloat { height + 10 }
}

extension EnvironmentValues {
    @Entry var choiceCellMetrics = ChoiceCellMetrics()
}

/// One selectable cell: optional leading emoji, title with an optional second line, trailing detail and a checkmark that draws itself in
/// (macOS 26 Draw On; scale and fade before 26).
struct ChoiceCell<Detail: View>: View {
    var leading: String?
    let title: String
    /// Grey, on the title's line.
    var secondary: String?
    var subtitle: String?
    let selected: Bool
    let action: () -> Void
    @ViewBuilder var detail: Detail
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.choiceCellMetrics) private var metrics

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                if let leading { Text(verbatim: leading).font(.system(size: 15)) }
                VStack(alignment: .leading, spacing: 1) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(title).font(OnboardingFont.text)
                        if let secondary { Text(secondary).font(OnboardingFont.detail).onboardingSecondary() }
                    }
                    .lineLimit(1)
                    if let subtitle { Text(subtitle).font(OnboardingFont.detail).onboardingSecondary() }
                }
                Spacer(minLength: 8)
                detail.font(OnboardingFont.detail) // the detail sets its own color (green «Установлен», grey size)
                ZStack {
                    if selected { checkmark }
                }
                .frame(width: 16)
            }
            .padding(.horizontal, metrics.inset)
            .frame(height: subtitle == nil ? metrics.height : metrics.twoLineHeight)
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
    init(leading: String? = nil, title: String, secondary: String? = nil, subtitle: String? = nil, selected: Bool, action: @escaping () -> Void) {
        self.init(leading: leading, title: title, secondary: secondary, subtitle: subtitle, selected: selected, action: action) { EmptyView() }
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
