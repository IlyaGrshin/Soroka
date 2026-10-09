import AppKit
import SorokaDelivery
import SorokaInput
import SwiftUI

enum OnboardingStep: Int, CaseIterable, Identifiable {
    // System audio is not here: Soroka asks for it when captions or a call recording first start.
    case welcome, languages, dictationKey, permissions, metrics, tryIt

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .welcome: AppInfo.name
        case .languages: String(localized: "Языки", comment: "Onboarding step")
        case .dictationKey: String(localized: "Клавиша диктовки", comment: "Onboarding step")
        case .permissions: String(localized: "Разрешения", comment: "Onboarding step")
        case .metrics: String(localized: "Технические метрики", comment: "Onboarding step: consent to send anonymous metrics")
        case .tryIt: String(localized: "Попробуйте", comment: "Onboarding step")
        }
    }

    var symbol: String {
        switch self {
        case .welcome: "waveform"
        case .languages: "character.bubble.fill"
        case .dictationKey: "keyboard.fill"
        case .permissions: "hand.raised.fill"
        case .metrics: "chart.bar.fill"
        case .tryIt: "text.bubble.fill"
        }
    }
}

/// macOS 27 Setup Assistant geometry (OnBoardingKit `OBTemplateView`, measured; plan.md «Онбординг как Ассистент
/// настройки»): 800×600 window, a 450 pt leading-aligned column with 175 pt margins, picture, 17 pt bold title,
/// 17 pt secondary body, the step's controls 27 pt below, a 63 pt button tray.
/// One type scale for the content under the header: 13 pt for what you read first (semibold for row titles),
/// 12 pt secondary for explanations, 2 pt extra line spacing on multi-line text.
enum OnboardingFont {
    // one step heavier over the sky background.
    static let heading = Font.system(size: 13, weight: .bold)
    static let text = Font.system(size: 13, weight: .medium)
    static let detail = Font.system(size: 12, weight: .medium)
    static let detailSpacing: CGFloat = 2
}

enum OnboardingLayout {
    static let window = CGSize(width: 540, height: 600) // narrower than Setup Assistant's 800
    /// Hidden-titlebar band the window adds above the content (measured: 32 pt on macOS 26+, 28 pt before).
    static var titlebar: CGFloat {
        if #available(macOS 26, *) { 32 } else { 28 }
    }
    static let column: CGFloat = 400 // 450 in Setup Assistant
    /// Top of the picture block (32 pt titlebar + 63 pt spacer).
    static let top: CGFloat = 95
    /// Picture block height: the title starts at y = 218 (7 pt below the 116 pt block).
    static let pictureHeight: CGFloat = 116
    static let titleGap: CGFloat = 7
    static let contentGap: CGFloat = 27
    static let tray: CGFloat = 63
    static let buttonInset: CGFloat = 20
    static let buttonMinWidth: CGFloat = 128
}

/// First-run setup in the Setup Assistant layout: what Soroka does, languages (the download starts on «Продолжить»
/// and continues during the next steps), the dictation key, permissions with live status, technical metrics and a
/// test field. Shown on launch until completed and whenever required setup goes missing. Steps change with a short push (fade only with Reduce Motion).
struct OnboardingView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismissWindow) private var dismissWindow
    @State private var step: OnboardingStep?
    /// Direction of the last step change: the new page comes in from the trailing edge going forward, from the
    /// leading edge going back.
    @State private var forward = true
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage(SettingsKey.onboardingCompleted) private var completed = false
    @AppStorage(SettingsKey.fnKeyConfirmed) private var fnKeyConfirmed = false

    /// Starts on the first unfinished required step when re-opened after setup went missing.
    init(initialStep: OnboardingStep? = nil) {
        _step = State(initialValue: initialStep)
    }

    var body: some View {
        let current = step ?? .welcome
        // A fixed canvas: the page and the tray are overlays on it, so neither a tall page nor the page push can move
        // the tray, and a page taller than the space above the tray is clipped (pages are written to fit; no scrolling).
        Color.clear
            .overlay(alignment: .top) {
                ZStack(alignment: .top) {
                    OnboardingPage(step: current) {
                        content(for: current)
                    }
                    .id(current)
                    .transition(pageTransition)
                }
                // over the sky, everything is white (no blue on blue).
                .tint(.white)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                .padding(.bottom, OnboardingLayout.tray)
                .clipped()
            }
            .overlay(alignment: .bottom) { tray(current) }
        // animated night-sky Metal background, white text over it.
        .environment(\.colorScheme, .dark)
        .background { OnboardingBackground() }
        // Transparent titlebar: the page is measured from the window's top edge, under the traffic lights. Before the
        // frame, so the page grows by the titlebar band and the tray sits at the window's bottom edge.
        .ignoresSafeArea(.container, edges: .top)
        // The window adds the titlebar band on top of this size, so 800×600 overall needs the band subtracted.
        .frame(width: OnboardingLayout.window.width, height: OnboardingLayout.window.height - OnboardingLayout.titlebar)
        .toolbar(removing: .title) // Setup Assistant shows only the traffic lights
        .task {
            #if DEBUG
            // `open -a "Soroka Dev" --args -onboardingDebugStep 3` opens that step (argument domain, nothing stored).
            if step == nil, UserDefaults.standard.object(forKey: "onboardingDebugStep") != nil {
                step = OnboardingStep(rawValue: UserDefaults.standard.integer(forKey: "onboardingDebugStep"))
            }
            #endif
            if step == nil { step = completed ? firstUnfinishedStep : .welcome }
            #if DEBUG
            // Previews set the permission state themselves (see the previews below); polling would overwrite it.
            if ProcessInfo.processInfo.environment["XCODE_RUNNING_FOR_PREVIEWS"] == "1" { return }
            #endif
            while !Task.isCancelled {
                model.refreshSetup()
                try? await Task.sleep(for: .seconds(1))
            }
        }
        // A menu-bar app has no Dock icon; show one while setup is open so the window is easy to find.
        .onAppear {
            NSApp.setActivationPolicy(.regular)
            NSApp.activate()
            // The window exists only after this pass; make it key so it has focus, not just visible.
            Task { @MainActor in
                NSApp.windows.first { $0.identifier?.rawValue.hasPrefix("onboarding") == true }?.makeKeyAndOrderFront(nil)
            }
        }
        .onDisappear { NSApp.setActivationPolicy(.accessory) }
    }

    /// A short push: the page slides 80 pt, scales slightly, blurs and cross-fades (a fade only with Reduce Motion).
    /// The button tray stays put.
    private func go(to new: OnboardingStep) {
        let old = step ?? .welcome
        guard new != old else { return }
        forward = new.rawValue > old.rawValue
        withAnimation(reduceMotion ? .easeInOut(duration: 0.2) : .smooth(duration: 0.35)) { step = new }
    }

    private var pageTransition: AnyTransition {
        if reduceMotion { return .opacity }
        let shift: CGFloat = 80
        return .asymmetric(insertion: .modifier(active: PagePush(x: forward ? shift : -shift, scale: 1.03), identity: .identity),
                           removal: .modifier(active: PagePush(x: forward ? -shift : shift, scale: 0.97), identity: .identity))
    }

    private var firstUnfinishedStep: OnboardingStep {
        OnboardingStep.allCases.first { isMissing($0) } ?? .tryIt
    }

    /// A required step whose requirement is not met (re-opening starts there; nothing blocks «Продолжить»).
    private func isMissing(_ step: OnboardingStep) -> Bool {
        switch step {
        case .welcome, .metrics, .tryIt: false
        case .languages: !model.hasDictationModel
        case .dictationKey: model.dictationKey.needsInputMonitoring && !model.fnKeyDoesNothing
        case .permissions:
            !model.micGranted || !model.accessibilityGranted
                || (model.dictationKey.needsInputMonitoring && !model.inputMonitoringGranted)
        }
    }

    /// Bottom tray: «Назад» bottom-left, the default button bottom-right, 20 pt from the edges.
    private func tray(_ current: OnboardingStep) -> some View {
        HStack {
            // no visible «Назад» (every choice can be changed in Settings); ⌘[ still pages back, as in
            // Finder and Safari.
            if let previous = OnboardingStep(rawValue: current.rawValue - 1) {
                Button("Назад") { go(to: previous) }
                    .keyboardShortcut("[", modifiers: .command)
                    .opacity(0)
                    .frame(width: 0, height: 0)
                    .accessibilityHidden(true)
            }
            Spacer()
            Button {
                advance(from: current)
            } label: {
                Text(primaryTitle(current)).trayLabel()
                    .foregroundStyle(Color(red: 0.06, green: 0.12, blue: 0.32)) // night-sky navy on white
            }
            .glassButtonStyle(prominent: true)
            .tint(.white)
            .keyboardShortcut(.defaultAction)
        }
        .controlSize(.extraLarge) // 36 pt, as the template's buttons
        .padding(.horizontal, OnboardingLayout.buttonInset)
        .padding(.bottom, OnboardingLayout.buttonInset)
        .frame(height: OnboardingLayout.tray, alignment: .bottom)
    }

    private func primaryTitle(_ current: OnboardingStep) -> LocalizedStringKey {
        switch current {
        case .welcome: "Начать"
        case .tryIt: "Начать диктовать"
        default: "Продолжить"
        }
    }

    private func advance(from current: OnboardingStep) {
        if current == .languages { LanguageTilesSection.startIfNeeded() }
        if let next = OnboardingStep(rawValue: current.rawValue + 1) {
            go(to: next)
        } else {
            completed = true
            dismissWindow(id: "onboarding")
        }
    }

    @ViewBuilder
    private func content(for step: OnboardingStep) -> some View {
        switch step {
        case .welcome: WelcomeBullets()
        case .languages: LanguageTilesSection()
        case .dictationKey: DictationKeyStep(fnKeyConfirmed: $fnKeyConfirmed)
        case .permissions: PermissionsStep()
        case .metrics: MetricsStep()
        case .tryIt: TryItStep()
        }
    }
}

private extension Text {
    /// Tray button title: 13 pt, at least 128 pt wide with the bezel.
    func trayLabel() -> some View {
        font(.system(size: 13)).frame(minWidth: OnboardingLayout.buttonMinWidth - 2 * 18) // .extraLarge bezel padding
    }
}

/// One Setup Assistant page: picture, title, body, then the step's controls; the column scrolls when it overflows.
struct OnboardingPage<Content: View>: View {
    let step: OnboardingStep
    @ViewBuilder var content: Content
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // the header (picture, title, body) is centered; the step's controls stay leading.
            VStack(spacing: 0) {
                picture
                    .frame(width: OnboardingLayout.column, height: OnboardingLayout.pictureHeight, alignment: .top)
                Text(step.title)
                    .font(.system(size: 17, weight: .heavy)) // heavier over the sky
                    .padding(.top, OnboardingLayout.titleGap)
                BalancedText {
                    Text(bodyText)
                        .font(.system(size: 17, weight: .medium))
                        .lineSpacing(4)
                        .onboardingSecondary()
                }
                .padding(.top, 8)
            }
            .multilineTextAlignment(.center)
            .frame(width: OnboardingLayout.column)
            content
                .padding(.top, OnboardingLayout.contentGap)
        }
        .frame(width: OnboardingLayout.column, alignment: .leading)
        .padding(.top, OnboardingLayout.top)
        .padding(.bottom, 24)
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder private var picture: some View {
        if step == .welcome {
            // 88 pt view, ≈ 72 pt of visible icon, as the template's app icon.
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 88, height: 88)
                .padding(.top, 1)
                .accessibilityHidden(true)
        } else {
            StepSymbol(name: step.symbol)
        }
    }

    private var bodyText: String {
        switch step {
        case .welcome:
            String(localized: "Диктовка, которая успевает за вами. Прямо на этом Mac.")
        case .languages:
            String(localized: "Выберите языки диктовки и звонков. Модели скачаются один раз и дальше работают без сети.")
        case .dictationKey:
            String(localized: "Удерживайте её, пока говорите. Изменить клавишу можно в настройках.")
        case .permissions:
            String(localized: "Soroka нужен доступ к микрофону, чтобы слышать вас, и Универсальный доступ, чтобы вставлять текст в поля.")
        case .metrics:
            String(localized: "Раз в день Soroka может отправлять обезличенные замеры скорости. Так мы узнаем, где её ускорить.")
        case .tryIt:
            String(localized: "Нажмите в поле, удерживайте \(model.dictationKey.name) и скажите что-нибудь. Отпустите клавишу, чтобы закончить.",
                   comment: "The argument is the dictation key, e.g. «Fn» or «right ⌥»")
        }
    }
}

/// Three key tiles; for Fn, the «Нажатие клавиши 🌐» setting under them (Input Monitoring is on «Разрешения»).
private struct DictationKeyStep: View {
    @Environment(AppModel.self) private var model
    @Binding var fnKeyConfirmed: Bool

    /// Three tiles in the 450 pt column: (450 − 2 × 9) / 3.
    private static func caption(_ key: DictationKey) -> String {
        switch key {
        case .fn: "Fn"
        case .rightOption: String(localized: "Правый ⌥", comment: "Dictation key caption under the key cap")
        case .rightCommand: String(localized: "Правый ⌘", comment: "Dictation key caption under the key cap")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            // The chosen key is a real cap, the others an outline skeleton. No tile, no ring.
            HStack(alignment: .top, spacing: 28) {
                ForEach(DictationKey.allCases) { key in
                    let selected = model.dictationKey == key
                    Button {
                        withAnimation(.spring(response: 0.45, dampingFraction: 0.72)) { model.dictationKey = key } // the key rises softly
                    } label: {
                        VStack(spacing: 10) {
                            switch key {
                            case .fn: KeyCapArt(symbol: "globe", name: "fn", solid: selected)
                            case .rightOption: KeyCapArt(symbol: "option", name: "option", solid: selected)
                            case .rightCommand: KeyCapArt(symbol: "command", name: "command", solid: selected)
                            }
                            // Short captions: the key cap already shows the symbol and the name.
                            Text(Self.caption(key))
                                .font(selected ? OnboardingFont.heading : OnboardingFont.text)
                                .foregroundStyle(selected ? .primary : .secondary)
                                .fixedSize()
                        }
                        .contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .frame(maxWidth: .infinity) // the keys sit together in the middle
            if model.dictationKey.needsInputMonitoring {
                fnKeyRow // Input Monitoring is on «Разрешения»
            } else {
                BalancedText {
                    Text(model.dictationKey.detail)
                        .font(OnboardingFont.detail)
                        .lineSpacing(OnboardingFont.detailSpacing)
                        .multilineTextAlignment(.center)
                        .onboardingSecondary()
                }
                .frame(maxWidth: .infinity)
            }
        }
    }

    /// «Нажатие клавиши 🌐» must be «действие не требуется», or holding Fn opens emoji or switches the language.
    private var fnKeyRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text("Нажатие клавиши \(Image(systemName: "globe"))", comment: "System Settings → Keyboard row; the image is the globe key")
                    .font(OnboardingFont.heading)
                Spacer()
                SetupStatusLabel(state: model.fnKeyDoesNothing ? .done : .missing,
                                 localized: model.fnKeyDoesNothing ? "Действие не требуется" : "Нужно «действие не требуется»")
                    .font(OnboardingFont.text)
            }
            if !model.fnKeyDoesNothing {
                Text("Иначе при удержании Fn macOS откроет эмодзи или сменит язык. В настройках **Клавиатура** выберите «действие не требуется».")
                    .font(OnboardingFont.detail)
                    .lineSpacing(OnboardingFont.detailSpacing)
                    .onboardingSecondary()
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    Button("Открыть настройки клавиатуры") { SystemSettingsPane.keyboard.open() }
                    // macOS 27 drops the preference key for "Do Nothing", so it can't always be read back.
                    if Permissions.fnKeyUsage == nil {
                        Button("«Действие не требуется» уже выбрано") { fnKeyConfirmed = true; model.refreshSetup() }
                    }
                }
                .controlSize(.small)
            }
        }
        .padding(10)
        .background(Color.primary.opacity(0.04), in: .rect(cornerRadius: ChoiceTileMetrics.cornerRadius, style: .continuous))
    }
}

/// Microphone, Accessibility and (Fn only) Input Monitoring: a row each with «Разрешить» or «Разрешено»; the longer
/// hints appear only under a row that is not granted yet.
private struct PermissionsStep: View {
    @Environment(AppModel.self) private var model
    /// Row icons, centered on one column.
    static let symbols = ["mic.fill", "accessibility.fill", "keyboard.fill"]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            PermissionRow(symbol: "mic.fill", title: "Микрофон",
                          reason: String(localized: "Чтобы слышать вас, пока вы держите клавишу.", comment: "Onboarding: why the microphone"),
                          granted: model.micGranted, asked: model.micStatus == .denied) {
                Task { await model.requestMicrophone() }
            } hint: {
                Text("Включите Soroka: **Системные настройки** → **Конфиденциальность и безопасность** → **Микрофон**.")
            }
            Divider()
            PermissionRow(symbol: "accessibility.fill", title: "Универсальный доступ",
                          reason: String(localized: "Чтобы вставлять текст туда, где стоит курсор.", comment: "Onboarding: why Accessibility"),
                          granted: model.accessibilityGranted,
                          asked: UserDefaults.standard.bool(forKey: "accessibilityRequested")) {
                model.requestAccessibility()
            } hint: {
                Text("Включите Soroka: **Системные настройки** → **Конфиденциальность и безопасность** → **Универсальный доступ**.")
            }
            if model.dictationKey.needsInputMonitoring {
                Divider()
                PermissionRow(symbol: "keyboard.fill", title: "Мониторинг ввода",
                              reason: String(localized: "Чтобы замечать нажатие Fn. Что вы печатаете, Soroka не видит.", comment: "Onboarding: why Input Monitoring"),
                              granted: model.inputMonitoringGranted,
                              asked: UserDefaults.standard.bool(forKey: "inputMonitoringRequested")) {
                    model.requestInputMonitoring()
                } hint: {
                    Text("Включите Soroka: **Системные настройки** → **Конфиденциальность и безопасность** → **Мониторинг ввода**.")
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("Статус не изменился?")
                        Button("Перезапустить Soroka") { model.relaunch() }.buttonStyle(.link)
                    }
                }
            }
        }
    }
}

private struct PermissionRow<Hint: View>: View {
    let symbol: String
    let title: LocalizedStringKey
    let reason: String
    let granted: Bool
    /// Asked before (this or an earlier launch): the hint shows from the start, not only after «Разрешить».
    let asked: Bool
    let request: () -> Void
    @ViewBuilder var hint: Hint
    /// «Разрешить» was pressed here: the system prompt may not appear again, so say where the switch is.
    @State private var pressed = false

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            LeadingSymbol(name: symbol, group: PermissionsStep.symbols)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(OnboardingFont.heading)
                // The System Settings path takes the reason's place, so the page never outgrows the window.
                if !granted, asked || pressed {
                    VStack(alignment: .leading, spacing: 2) { hint }
                        .font(OnboardingFont.detail)
                        .lineSpacing(OnboardingFont.detailSpacing)
                        .onboardingSecondary()
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.opacity)
                } else {
                    BalancedText(alignment: .leading) {
                        Text(reason)
                            .font(OnboardingFont.detail)
                            .lineSpacing(OnboardingFont.detailSpacing)
                            .onboardingSecondary()
                    }
                    .transition(.opacity)
                }
            }
            Spacer(minLength: 12)
            if granted {
                // A larger green check alone: the row's title already says what is granted.
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 22))
                    .symbolRenderingMode(.palette)
                    .foregroundStyle(.white, .green) // white check on a green disc
                    .transition(.scale(scale: 0.6).combined(with: .opacity))
                    .accessibilityLabel(Text("Разрешено"))
            } else {
                Button("Разрешить") {
                    pressed = true
                    request()
                }
                    .glassButtonStyle(prominent: false)
                    .fixedSize()
            }
        }
        .padding(.vertical, 10)
        // The hint unfolds and «Разрешить» turns into «Разрешено» smoothly.
        .animation(.smooth(duration: 0.3), value: granted)
        .animation(.smooth(duration: 0.3), value: pressed)
    }
}

/// Consent to anonymous technical metrics, as Setup Assistant's «Аналитика»: two cells, «Отправлять» preselected
/// (the user's decision, 2026-10-10).
/// The full payload («Что отправляется…») lives in the developer settings, not here.
private struct MetricsStep: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            MetricsChoiceSection()
            VStack(alignment: .leading, spacing: 6) {
                Text(TelemetryCopy.neverSent)
                Text("Изменить решение можно в Настройках, в разделе «Конфиденциальность».")
            }
            .font(OnboardingFont.detail)
            .lineSpacing(OnboardingFont.detailSpacing)
            .onboardingSecondary()
            .fixedSize(horizontal: false, vertical: true)
        }
        .onAppear { Telemetry.shared.asked = true } // offered once: no launch prompt later
        // «Отправлять» is preselected (2026-10-10): leaving the page without a choice keeps it.
        .onDisappear { if Telemetry.shared.consent == .undecided { Telemetry.shared.choose(true) } }
    }
}

/// «Отправлять» / «Не отправлять» as two cells of a grouped section with a trailing checkmark; undecided shows
/// «Отправлять» selected.
private struct MetricsChoiceSection: View {
    @Bindable private var telemetry = Telemetry.shared

    var body: some View {
        let send = telemetry.consent != .declined
        ChoiceCellGroup {
            ChoiceCell(title: String(localized: "Отправлять"), selected: send) { telemetry.choose(true) }
            Divider().padding(.leading, 12)
            ChoiceCell(title: String(localized: "Не отправлять"), selected: !send) { telemetry.choose(false) }
        }
    }
}

private struct TryItStep: View {
    @Environment(AppModel.self) private var model
    @FocusState private var focused: Bool

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 10) {
            TextEditor(text: $model.tryItText)
                .font(.title3)
                // No Writing Tools / «Ask Siri» affordance in the test field: it's for dictation only.
                .writingToolsBehavior(.disabled)
                .focused($focused)
                .scrollContentBackground(.hidden)
                .padding(10)
                .background(Color.primary.opacity(0.05), in: .rect(cornerRadius: ChoiceTileMetrics.cornerRadius))
                .overlay(alignment: .topLeading) {
                    if model.tryItText.isEmpty {
                        Text("Например: «Привет, это проверка диктовки»")
                            .font(.title3).foregroundStyle(.tertiary)
                            .padding(.horizontal, 15).padding(.vertical, 10)
                            .allowsHitTesting(false)
                    }
                }
                .frame(height: 130)
            HStack(alignment: .firstTextBaseline) {
                DictationStatus(phase: model.phase)
                Spacer()
                if !model.tryItText.isEmpty {
                    Button("Очистить") { model.tryItText = "" }.controlSize(.small)
                }
            }
            // The same wait as on «Языки» (downloads still running, or the recognizer being prepared), then the quiet
            // background line once dictation works.
            SetupStatusLine()
        }
        .onAppear {
            model.tryItActive = true
            focused = true
        }
        .onDisappear { model.tryItActive = false }
    }
}

/// One-line dictation state for the "try it" step.
struct DictationStatus: View {
    let phase: AppModel.Phase
    @AppStorage(SettingsKey.dictationKey) private var key = DictationKey.fn.rawValue

    var body: some View {
        switch phase {
        case .ready: SetupStatusLabel(state: .done, localized: "Готово, удерживайте \((DictationKey(rawValue: key) ?? .fn).name)")
        case .listening: Label("Слушаю…", systemImage: "waveform").symbolEffect(.variableColor.iterative).foregroundStyle(.red)
        case .processing: Label("Распознаю…", systemImage: "ellipsis")
        case .starting:
            // Progress and time left: `SetupStatusLine` under it.
            Label("Готовлю диктовку…", systemImage: "hourglass").onboardingSecondary()
        case .needsSetup: SetupStatusLabel(state: .missing, localized: "Настройка не завершена")
        case .failed(let message): SetupStatusLabel(state: .missing, text: message).lineLimit(2)
        }
    }
}

#Preview("Добро пожаловать") {
    OnboardingView(initialStep: .welcome)
        .environment(AppModel(autoStart: false))
}

#Preview("Языки") {
    OnboardingView(initialStep: .languages)
        .environment(AppModel(autoStart: false))
}

#Preview("Клавиша диктовки") {
    OnboardingView(initialStep: .dictationKey)
        .environment(AppModel(autoStart: false))
}

#Preview("Разрешения") {
    OnboardingView(initialStep: .permissions)
        .environment(AppModel(autoStart: false))
}

#Preview("Разрешения: не выдано") {
    let model = AppModel(autoStart: false)
    model.micStatus = .denied
    return OnboardingView(initialStep: .permissions)
        .environment(model)
}

#Preview("Клавиша: Fn не настроена") {
    let model = AppModel(autoStart: false)
    model.dictationKey = .fn
    return OnboardingView(initialStep: .dictationKey)
        .environment(model)
}

#if DEBUG // `ModelDelivery.preview` is Debug-only
#Preview("Языки: нет сети") {
    let delivery = ModelDelivery.preview(activity: .failed(DeliveryError.offline.localizedDescription))
    return OnboardingPage(step: .languages) { LanguageTilesSection(delivery: delivery) }
        .frame(width: OnboardingLayout.window.width, height: OnboardingLayout.window.height, alignment: .top)
        .background(.background)
        .ignoresSafeArea(.container, edges: .top)
        .environment(AppModel(autoStart: false))
}
#endif

#Preview("Технические метрики") {
    OnboardingView(initialStep: .metrics)
        .environment(AppModel(autoStart: false))
}

#Preview("Попробуйте") {
    OnboardingView(initialStep: .tryIt)
        .environment(AppModel(autoStart: false))
}

/// The step picture: drawn stroke by stroke as the page comes in (macOS 26 Draw On; a plain appear before 26 and
/// with Reduce Motion).
private struct StepSymbol: View {
    let name: String
    @State private var shown = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack(alignment: .topLeading) {
            if shown || reduceMotion {
                if #available(macOS 26, *) {
                    symbol.transition(.symbolEffect(.drawOn.byLayer))
                } else {
                    symbol.transition(.symbolEffect(.appear))
                }
            }
        }
        // The visible glyph centered on the column (side bearings differ left and right).
        .offset(x: SymbolBearing.centerShift(name, pointSize: Self.pointSize))
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .accessibilityHidden(true)
        .task {
            // After the page push has mostly landed.
            try? await Task.sleep(for: .milliseconds(150))
            withAnimation(.smooth(duration: 0.6)) { shown = true }
        }
    }

    private static let pointSize: CGFloat = 80
    private var symbol: some View {
        Image(systemName: name)
            .font(.system(size: Self.pointSize))
            .symbolRenderingMode(.hierarchical)
            .foregroundStyle(.secondary)
    }
}

/// One side of the page push: offset, slight scale, blur and fade.
private struct PagePush: ViewModifier {
    var x: CGFloat = 0
    var scale: CGFloat = 1
    var blur: CGFloat = 6
    var opacity: Double = 0

    static let identity = PagePush(x: 0, scale: 1, blur: 0, opacity: 1)

    func body(content: Content) -> some View {
        content
            .scaleEffect(scale)
            .blur(radius: blur)
            .offset(x: x)
            .opacity(opacity)
    }
}

/// Three points about the app on the welcome page, short as Telegram's intro (fast, everywhere, private by design):
/// tinted symbol, bold title, one secondary line.
private struct WelcomeBullets: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            bullet("bolt.fill", "Быстрее, чем печатать", "Текст появляется по ходу речи, а не после. В любом поле любого приложения.")
            bullet("lock.fill", "Приватно by design", "Без облака и без аккаунта. Звук не покидает этот Mac и не хранится.")
            bullet("airplane", "Работает офлайн", "Распознаёт на этом Mac. Сеть нужна, только чтобы один раз скачать модели.")
        }
        // The block is as wide as its widest row and centered under the centered header; rows stay leading.
        .frame(maxWidth: .infinity)
    }

    private func bullet(_ symbol: String, _ title: LocalizedStringKey, _ detail: LocalizedStringKey) -> some View {
        HStack(alignment: .top, spacing: 12) {
            // The same style as the permission rows: hierarchical, secondary.
            LeadingSymbol(name: symbol, group: ["bolt.fill", "lock.fill", "airplane"])
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(OnboardingFont.heading)
                BalancedText(alignment: .leading) {
                    Text(detail).font(OnboardingFont.detail).lineSpacing(OnboardingFont.detailSpacing).onboardingSecondary()
                }
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// Where an SF Symbol's glyph actually is inside its image (symbols carry side bearings), so pictures and row icons
/// can line up with the text and with each other.
@MainActor enum SymbolBearing {
    private static var cache: [String: ClosedRange<CGFloat>] = [:]

    /// Horizontal extent of the visible glyph, measured once per symbol and size from a 2× bitmap.
    static func visible(_ name: String, pointSize: CGFloat) -> ClosedRange<CGFloat> {
        let key = "\(name)@\(pointSize)"
        if let cached = cache[key] { return cached }
        let configuration = NSImage.SymbolConfiguration(pointSize: pointSize, weight: .regular)
        guard let image = NSImage(systemSymbolName: name, accessibilityDescription: nil)?.withSymbolConfiguration(configuration),
              let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(image.size.width * 2), pixelsHigh: Int(image.size.height * 2),
                                         bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                         colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)
        else { return 0...0 }
        rep.size = image.size
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        image.draw(in: NSRect(origin: .zero, size: image.size))
        NSGraphicsContext.restoreGraphicsState()
        func inked(_ x: Int) -> Bool {
            (0..<rep.pixelsHigh).contains { (rep.colorAt(x: x, y: $0)?.alphaComponent ?? 0) > 0.1 }
        }
        let first = (0..<rep.pixelsWide).first(where: inked) ?? 0
        let last = (0..<rep.pixelsWide).last(where: inked) ?? 0
        let range = CGFloat(first) / 2...CGFloat(last + 1) / 2
        cache[key] = range
        return range
    }

    static func left(_ name: String, pointSize: CGFloat) -> CGFloat { visible(name, pointSize: pointSize).lowerBound }

    /// Shift that puts the visible glyph's center on the image's center.
    static func centerShift(_ name: String, pointSize: CGFloat) -> CGFloat {
        let configuration = NSImage.SymbolConfiguration(pointSize: pointSize, weight: .regular)
        guard let width = NSImage(systemSymbolName: name, accessibilityDescription: nil)?
            .withSymbolConfiguration(configuration)?.size.width else { return 0 }
        let glyph = visible(name, pointSize: pointSize)
        return width / 2 - (glyph.lowerBound + glyph.upperBound) / 2
    }
}

/// A row icon in a column as wide as the widest glyph of its group: the widest one starts at the row's leading edge
/// and every glyph is centered on the column, so the icons of a list line up with each other.
struct LeadingSymbol: View {
    let name: String
    /// All icons of the list this row belongs to.
    let group: [String]
    var pointSize: CGFloat = 22

    var body: some View {
        let glyph = SymbolBearing.visible(name, pointSize: pointSize)
        let column = group.map { SymbolBearing.visible($0, pointSize: pointSize) }.map { $0.upperBound - $0.lowerBound }.max() ?? 0
        Image(systemName: name)
            .font(.system(size: pointSize))
            .offset(x: column / 2 - (glyph.lowerBound + glyph.upperBound) / 2)
            .frame(width: column, alignment: .leading)
            .accessibilityHidden(true)
    }
}

extension View {
    /// secondary (semi-transparent white) onboarding text screens over the sky (softer than plusLighter).
    func onboardingSecondary() -> some View {
        foregroundStyle(.secondary).blendMode(.screen)
    }
}

/// `text-wrap: balance` for SwiftUI: lays the text out at the narrowest width that keeps its line count, so the lines
/// come out about equally long instead of a full line and a short tail.
struct BalancedText: Layout {
    /// Where the balanced (narrower) text sits in the offered width.
    var alignment: HorizontalAlignment = .center

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let text = subviews.first else { return .zero }
        let width = balancedWidth(text, proposal.width ?? .infinity)
        // Reports the balanced width, so a stack of balanced rows is only as wide as its widest row.
        return CGSize(width: width, height: text.sizeThatFits(.init(width: width, height: nil)).height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let text = subviews.first else { return }
        let width = balancedWidth(text, bounds.width)
        if alignment == .leading {
            text.place(at: CGPoint(x: bounds.minX, y: bounds.minY), anchor: .topLeading, proposal: .init(width: width, height: nil))
        } else {
            text.place(at: CGPoint(x: bounds.midX, y: bounds.minY), anchor: .top, proposal: .init(width: width, height: nil))
        }
    }

    private func balancedWidth(_ text: LayoutSubview, _ available: CGFloat) -> CGFloat {
        let natural = text.sizeThatFits(.init(width: available, height: nil))
        let oneLine = text.sizeThatFits(.init(width: nil, height: nil))
        guard available.isFinite, natural.height > oneLine.height + 0.5 else { return min(oneLine.width, available) }
        let height = natural.height
        var low = available / 2, high = available
        for _ in 0..<10 { // binary search for the narrowest width without an extra line
            let mid = (low + high) / 2
            if text.sizeThatFits(.init(width: mid, height: nil)).height > height + 0.5 { low = mid } else { high = mid }
        }
        return high.rounded(.up)
    }
}
