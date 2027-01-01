#if DEBUG
import AppKit
import SwiftUI

// Prototype, Soroka Dev only (`defaults write com.grshn.soroka.dev animatedMenu -bool YES`, then relaunch): the magpie
// flies out of the menu bar into the menu's header while the glass card grows under it, as the dot does in ChatGPT.
// `MenuBarExtra` draws its window and icon separately and can't do this, so here the status item and the panel are ours.
//
// One transparent panel covers the icon's slot and the card: the magpie never changes windows on its way.
// On a second display the icon's copy stays empty while the menu is open.

/// Everything the panel draws. Coordinates are the panel's own, y down.
@MainActor @Observable final class MenuBarPanelState {
    /// The card: 0 closed, 1 open.
    var progress = 0.0
    /// The magpie: 0 in the menu bar, 1 in the header. Trails the card by a frame or two.
    var lift = 0.0
    /// The title fades in late on the way out and leaves together with the card.
    var opening = true
    var slot = CGRect.zero
    var card = CGRect.zero
    /// The menu bar's own icon colour (it follows the wallpaper, not the app's appearance).
    var barTint = Color.white
}

/// Owns the status item and the panel, opens and closes the menu.
@MainActor final class MenuBarPanelController: NSObject, NSWindowDelegate {
    static var isEnabled: Bool { UserDefaults.standard.bool(forKey: SettingsKey.animatedMenu) }

    // Critically damped, fitted to a 60 fps recording of ChatGPT's menu.
    private static let openSpring = Animation.spring(duration: 0.39, bounce: 0)
    private static let closeSpring = Animation.spring(duration: 0.32, bounce: 0)
    private static let liftDelay = 0.033
    private static let closeTime = 0.45

    private static let gap: CGFloat = 5          // menu bar → card
    private static let margin: CGFloat = 60      // room for the glass shadow
    private static let panelHeight: CGFloat = 640

    private let model: AppModel
    private let state = MenuBarPanelState()
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let panel = MenuPanelWindow(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                                        backing: .buffered, defer: false)
    private var isOpen = false
    private var openedAt = ContinuousClock.now
    private var monitors: [Any] = []
    private var ticker: Task<Void, Never>?
    private var retirement: Task<Void, Never>?

    init(model: AppModel) {
        self.model = model
        super.init()
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = false
        panel.isReleasedWhenClosed = false
        panel.animationBehavior = .none
        panel.hidesOnDeactivate = false
        panel.level = .popUpMenu
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        panel.delegate = self
        if let button = item.button {
            button.target = self
            button.action = #selector(toggle)
            button.sendAction(on: [.leftMouseDown, .rightMouseDown])
        }
        NotificationCenter.default.addObserver(self, selector: #selector(applyVisibility),
                                               name: UserDefaults.didChangeNotification, object: nil)
        applyVisibility()
        trackPhase()
        // Building the card takes longer than a frame, so it waits ready in the hidden panel (and doesn't redraw there).
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [self] in prepareContent() }
    }

    @objc private func applyVisibility() {
        let visible = !UserDefaults.standard.bool(forKey: SettingsKey.hideMenuBarIcon)
        if item.isVisible != visible { item.isVisible = visible }
    }

    // MARK: Icon

    /// Redraws the icon now and on every change of the dictation state.
    private func trackPhase() {
        withObservationTracking {
            let phase = model.phase
            let symbol = model.menuBarSymbol
            item.button?.setAccessibilityLabel(String(localized: "\(AppInfo.name): \(phase.title)"))
            ticker?.cancel()
            drawIcon(symbol: symbol, value: nil)
            let steps = MenuBarIcon.steps(for: phase)
            guard !steps.isEmpty, !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else { return }
            ticker = Task { [weak self] in
                var tick = 0
                while !Task.isCancelled {
                    self?.drawIcon(symbol: symbol, value: steps[tick % steps.count])
                    tick += 1
                    try? await Task.sleep(for: .milliseconds(phase == .listening ? 240 : 280))
                }
            }
        } onChange: { [weak self] in
            Task { @MainActor in self?.trackPhase() }
        }
    }

    private func drawIcon(symbol: String?, value: Double?) {
        let image: NSImage? = if let symbol {
            value.map { NSImage(systemSymbolName: symbol, variableValue: $0, accessibilityDescription: nil) }
                ?? NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        } else {
            NSImage(named: "MenuBarMagpie")
        }
        image?.isTemplate = true
        // While the panel shows, it draws the icon; the button only keeps the width.
        item.button?.image = panel.isVisible ? NSImage(size: image?.size ?? .init(width: 18, height: 18)) : image
    }

    // MARK: Open and close

    @objc private func toggle() {
        if isOpen { close() } else { open() }
    }

    private func open() {
        guard let button = item.button, let bar = button.window, let screen = bar.screen else { return }
        isOpen = true
        if !panel.isVisible {
            place(button: button, slot: bar.frame, screen: screen)
            state.opening = true
            openedAt = .now
            prepareContent()
            panel.contentView?.layoutSubtreeIfNeeded()
            panel.makeKeyAndOrderFront(nil)
            trackPhase() // empties the button
            installMonitors()
        }
        // The new window draws its first frame (the icon at rest) before the motion starts, or the motion's own first
        // frames are dropped.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.03) { [self] in
            if isOpen { move(to: 1, Self.openSpring) }
        }
    }

    private func prepareContent() {
        guard !(panel.contentView is NSHostingView<MenuBarPanelContent>) else { return }
        let host = NSHostingView(rootView: MenuBarPanelContent(state: state, model: model))
        host.sizingOptions = []
        panel.contentView = host
        host.layoutSubtreeIfNeeded()
    }

    private func close() {
        guard isOpen else { return }
        isOpen = false
        // Turned back halfway: the title isn't there yet and must not flash.
        if openedAt.duration(to: .now) > .milliseconds(450) { state.opening = false }
        move(to: 0, Self.closeSpring)
    }

    private func move(to target: Double, _ spring: Animation) {
        retirement?.cancel()
        // Only the system setting: Soroka's own «Анимация» is a hidden leftover.
        guard !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else {
            state.progress = target
            state.lift = target
            if target == 0 { retire() }
            return
        }
        withAnimation(spring) { state.progress = target }
        withAnimation(spring.delay(Self.liftDelay)) { state.lift = target }
        guard target == 0 else { return }
        // The icon is within a fraction of a point of its slot by then. SwiftUI's own completion waits for the spring's
        // last tail, about a second in which the invisible panel would still hold the keyboard.
        retirement = Task { [weak self] in
            try? await Task.sleep(for: .seconds(Self.closeTime))
            if !Task.isCancelled { self?.retire() }
        }
    }

    private func retire() {
        guard panel.isVisible else { return }
        panel.orderOut(nil)
        monitors.forEach(NSEvent.removeMonitor)
        monitors = []
        trackPhase() // the button draws the icon again
    }

    private func place(button: NSStatusBarButton, slot: CGRect, screen: NSScreen) {
        let width = MenuBarView.width + 2 * Self.margin
        let edges = (screen.visibleFrame.minX + 8)...(screen.visibleFrame.maxX - 8 - MenuBarView.width)
        let cardX = min(max(slot.midX - MenuBarView.width / 2, edges.lowerBound), edges.upperBound).rounded()
        let frame = CGRect(x: cardX - Self.margin, y: screen.frame.maxY - Self.panelHeight, width: width, height: Self.panelHeight)
        panel.setFrame(frame, display: false)
        state.slot = CGRect(x: slot.minX - frame.minX, y: frame.maxY - slot.maxY, width: slot.width, height: slot.height)
        // The height stays: the card reports it only when it changes, and clicks are checked against it.
        state.card = CGRect(x: Self.margin, y: screen.frame.maxY - screen.visibleFrame.maxY + Self.gap,
                            width: MenuBarView.width, height: state.card.height)
        let dark = button.effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        state.barTint = dark ? .white : .black
    }

    // MARK: Dismissal

    private func installMonitors() {
        let clicks: NSEvent.EventTypeMask = [.leftMouseDown, .rightMouseDown]
        let global = NSEvent.addGlobalMonitorForEvents(matching: clicks) { [weak self] _ in
            MainActor.assumeIsolated { self?.close() }
        }
        let local = NSEvent.addLocalMonitorForEvents(matching: [clicks, .keyDown]) { [weak self] event in
            MainActor.assumeIsolated { self?.handles(event) == true } ? nil : event
        }
        monitors = [global, local].compactMap(\.self)
    }

    /// True: the event was for the menu itself (Esc, a click beside the card or on the icon).
    private func handles(_ event: NSEvent) -> Bool {
        guard event.window === panel else { return false } // e.g. the «Подробнее» popover
        if event.type == .keyDown {
            guard event.keyCode == 53 else { return false }
            close()
            return true
        }
        let point = CGPoint(x: event.locationInWindow.x, y: panel.frame.height - event.locationInWindow.y)
        if state.slot.contains(point) {
            toggle()
            return true
        }
        if state.card.contains(point) { return !isOpen }
        close()
        return true
    }

    /// Another window took over (Settings opened from the menu, ⌘Tab). The menu's own popovers don't count.
    func windowDidResignKey(_ notification: Notification) {
        DispatchQueue.main.async { [self] in
            if NSApp.keyWindow?.parent !== panel { close() }
        }
    }
}

private final class MenuPanelWindow: NSPanel {
    override var canBecomeKey: Bool { true }
    // AppKit would push the panel below the menu bar.
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }
}

// MARK: - Drawing

private struct MenuBarPanelContent: View {
    let state: MenuBarPanelState
    let model: AppModel

    var body: some View {
        ZStack(alignment: .topLeading) {
            MenuCard(progress: state.progress, state: state)
            FlyingGlyph(lift: state.lift, state: state, phase: model.phase, symbol: model.menuBarSymbol)
        }
        .ignoresSafeArea()
        .environment(model)
    }
}

// Two views, each with its own animatable value: in one view the two springs (one of them delayed) merge and overshoot.

/// The icon's slot in the menu bar and the card under it.
private struct MenuCard: View, Animatable {
    var progress: Double
    let state: MenuBarPanelState

    nonisolated var animatableData: Double {
        get { progress }
        set { progress = newValue }
    }

    var body: some View {
        let slot = state.slot
        let card = state.card
        ZStack(alignment: .topLeading) {
            Color.clear
            Capsule()
                .fill(state.barTint.opacity(0.16 * progress))
                .frame(width: slot.width, height: min(slot.height, 24))
                .position(x: slot.midX, y: slot.midY)
            Image(systemName: "chevron.up")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(state.barTint)
                .opacity(ramp(progress, 0.6, 0.95))
                .position(x: slot.midX, y: slot.midY)
                .accessibilityHidden(true)
            MenuBarView()
                .environment(\.menuHeaderReveal, state.opening ? ramp(progress, 0.75, 0.97) : 1)
                .glassCard(in: .rect(cornerRadius: 26, style: .continuous))
                .onGeometryChange(for: CGFloat.self, of: \.size.height) { state.card.size.height = $0 }
                .geometryGroup() // the card moves as one: nothing inside animates its own way to its place
                .scaleEffect(max(0.01, progress), anchor: UnitPoint(x: (slot.midX - card.minX) / card.width, y: 0))
                .opacity(pow(max(0, progress), 1.5))
                .offset(x: card.minX, y: card.minY)
        }
    }
}

/// The menu bar icon turning into the header's: the same magpie, larger, landing
/// in the header's glass circle (the circle belongs to the card and grows with it).
private struct FlyingGlyph: View, Animatable {
    var lift: Double
    let state: MenuBarPanelState
    let phase: AppModel.Phase
    let symbol: String?

    nonisolated var animatableData: Double {
        get { lift }
        set { lift = newValue }
    }

    private static let size = 36.0
    private var barTint: Color { state.barTint }

    var body: some View {
        let slot = state.slot
        let card = state.card
        let color = ramp(lift, 0.05, 0.5)
        ZStack {
            Group {
                if let symbol {
                    Image(systemName: symbol).font(.system(size: 26)).foregroundStyle(barTint).opacity(1 - color)
                    Image(systemName: phase.symbol).font(.system(size: 26)).foregroundStyle(phase.tint).opacity(color)
                } else {
                    magpie.foregroundStyle(barTint) // stays underneath: two half-faded copies would look see-through
                    magpie.foregroundStyle(.primary).opacity(color) // white on dark glass, dark on light
                }
            }
            .scaleEffect(start + (1 - start) * lift)
        }
        .position(x: slot.midX + (card.midX - slot.midX) * lift,
                  y: slot.midY + (card.minY + StatusHeader.glyphCenterY - slot.midY) * lift)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    /// The menu bar's size relative to the header's.
    private var start: Double { symbol == nil ? 18 / Self.size : 15 / 26 }

    private var magpie: some View {
        Image(decorative: "MenuBarMagpie").resizable().frame(width: Self.size, height: Self.size)
    }
}

/// 0 before `from`, 1 after `to`, smooth in between.
private func ramp(_ value: Double, _ from: Double, _ to: Double) -> Double {
    let t = min(1, max(0, (value - from) / (to - from)))
    return t * t * (3 - 2 * t)
}
#endif
