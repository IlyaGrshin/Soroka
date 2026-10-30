import AppKit
import SorokaInput

/// Dictation overlay at the text caret: on `begin` the caret thickens and lights up with the Apple Intelligence
/// palette; live text springs it open into a bubble where words flow in; committed text flows back into the caret
/// while it is inserted; `finish` collapses everything into the caret and fades it out.
///
/// The real caret cannot be restyled, so this is a borderless, non-activating, click-through panel over the caret
/// (all Spaces, above full-screen apps, never key). It follows the caret (re-queried ≤ 10 Hz while visible) and does
/// no work while hidden. Usage:
///
///     overlay.begin()                                   // Fn down
///     overlay.update(text: partial, final: false)       // DictationEvent.partial (or update(stable:volatile:))
///     overlay.update(text: segmentText, final: true)    // DictationEvent.segment, right before inserting it
///     overlay.update(stable:volatile:skipping:pouring:) // live insertion: stable words going into the field now
///     await overlay.finish { await insertTheRest() }    // Fn up
///     overlay.cancel()                                  // Fn chord / error
///     overlay.begin(notice: status); overlay.cancel()  // Fn held before dictation works
///     overlay.warn(problem) … overlay.clearWarning()    // the microphone hears nothing: amber, what to do
///     overlay.hint(text)                                // hands-free dictation: how to end it, until words come
@MainActor
final class CaretOverlay {
    /// Panel size: room for the widest bubble plus the glow, around the caret. Moved only if the caret leaves it.
    private static let regionSize = CGSize(width: 1040, height: 440)
    /// Where the caret sits inside the panel (top-left based): space left/up for bubbles pushed off screen edges.
    private static let caretAnchor = CGPoint(x: 300, y: 150)
    private static let glowMargin: CGFloat = 40

    private let panel: OverlayPanel
    private let view: CaretOverlayView
    private var location: CaretLocation?
    /// Status shown in the bubble instead of dictated text (`begin(notice:)`, `warn`, `hint`).
    private var notice: String?
    /// `warn` or `hint` text is in the bubble: dictated text replaces it, and it never pours into the caret.
    private var showingNotice = false
    private var session = 0
    private var active = false
    private var trackTask: Task<Void, Never>?
    private var clearTask: Task<Void, Never>?
    private var activationObserver: NSObjectProtocol?

    init() {
        let frame = CGRect(origin: .zero, size: Self.regionSize)
        panel = OverlayPanel(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
        panel.isFloatingPanel = true
        panel.level = .popUpMenu
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = false
        panel.ignoresMouseEvents = true
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.animationBehavior = .none
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle, .transient]
        view = CaretOverlayView(frame: frame)
        panel.contentView = view

        // Chromium browsers need ~2 s after accessibility is switched on before they expose the focused field:
        // do it when such an app comes forward, not when the user is already holding Fn. (Electron apps answer
        // within ~100 ms and are switched on lazily, on first dictation.)
        activationObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
        ) { _ in
            Task.detached(priority: .utility) { CaretLocator.shared.prepareFrontmostApp() }
        }
    }

    // MARK: - API

    /// Shows the glowing caret at `location`, or at a freshly located caret.
    /// `notice`: a status for the bubble (models still loading); no dictated text follows.
    func begin(at location: CaretLocation? = nil, notice: String? = nil) {
        self.notice = notice
        showingNotice = false
        view.warning = false
        session += 1
        let session = session
        active = true
        clearTask?.cancel()
        if let location {
            present(location)
        } else {
            Task {
                let found = await Self.locate(Self.beginOptions)
                guard self.session == session, self.active, let found else { return }
                self.present(found)
            }
        }
    }

    /// A problem instead of dictated text (the microphone records nothing): the glow turns amber and `text`, what to
    /// do, shows dimmed in the bubble. Dictated text arriving or `clearWarning()` turns it back.
    func warn(_ text: String) { show(notice: text, warning: true) }

    /// A dimmed hint in the bubble (hands-free dictation: how to end it) until dictated text replaces it.
    func hint(_ text: String) { show(notice: text, warning: false) }

    private func show(notice text: String, warning: Bool) {
        guard active else { return }
        clearTask?.cancel()
        notice = text
        showingNotice = true
        view.warning = warning
        guard location != nil else { return } // `present` shows the notice
        view.setText(text, volatileCount: text.split(whereSeparator: \.isWhitespace).count)
    }

    /// The problem is gone (sound came back): the caret turns blue again and the notice leaves.
    func clearWarning() {
        guard active, view.warning else { return }
        endNotice()
        view.setText("")
    }

    private func endNotice() {
        notice = nil
        showingNotice = false
        view.warning = false
    }

    /// Live text (`final: false`): shown in the bubble; empty text closes it shortly unless more arrives.
    /// Final text (`final: true`): it is being inserted now — it flows into the caret and the bubble closes.
    /// `firstIndex`: words of the dictation already in the field before `text` (live insertion).
    func update(text: String, final: Bool, firstIndex: Int = 0) {
        guard active else { return }
        clearTask?.cancel()
        if location?.isSecure == true { return } // never echo dictation next to a password field
        if showingNotice {
            guard !text.isEmpty else { return } // a cleared partial must not take the notice away
            endNotice()
        }
        if final {
            if !text.isEmpty { view.setText(text, firstIndex: firstIndex) }
            // Let the final wording land for a beat, then pour it into the caret.
            clearTask = Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(140))
                guard !Task.isCancelled, let self, self.active else { return }
                self.view.commit()
                self.caretMayHaveMoved()
            }
        } else if text.isEmpty {
            // The pipeline clears the partial right before a segment arrives: don't close/reopen in between.
            clearTask = Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(350))
                guard !Task.isCancelled, let self, self.active else { return }
                self.view.setText("")
            }
        } else {
            view.setText(text)
        }
    }

    /// Streaming partial: `stable` words in the primary color, the `volatile` tail dimmed (it may still change).
    /// Live insertion: the first `skipping` words are already in the field (not shown); the next `pouring` words
    /// are being inserted now and flow into the caret.
    func update(stable: String, volatile: String, skipping: Int = 0, pouring: Int = 0) {
        let all = [stable, volatile].filter { !$0.isEmpty }.joined(separator: " ").split(whereSeparator: \.isWhitespace)
        let volatileCount = volatile.split(whereSeparator: \.isWhitespace).count
        let shown = all.dropFirst(skipping)
        let text = shown.joined(separator: " ")
        guard active, !text.isEmpty else { return update(text: "", final: false) }
        clearTask?.cancel()
        if location?.isSecure == true { return }
        if showingNotice { endNotice() }
        let volatileShown = min(volatileCount, shown.count)
        view.setText(text, volatileCount: volatileShown, firstIndex: skipping)
        guard pouring > 0 else { return }
        let rest = shown.dropFirst(pouring)
        view.pour(pouring, remaining: rest.joined(separator: " "), volatileCount: min(volatileShown, rest.count),
                  firstIndex: skipping + pouring)
        caretMayHaveMoved()
    }

    /// Re-locate now (after an insertion) instead of waiting for the next tracking tick.
    func caretMayHaveMoved() {
        guard active else { return }
        let session = session
        Task {
            try? await Task.sleep(for: .milliseconds(40)) // let the target app apply the insertion
            let found = await Self.locate(Self.trackOptions)
            guard self.session == session else { return }
            self.caretChanged(found)
        }
    }

    /// Collapses into the caret while `insert` runs, then follows the caret to where the text ended and fades out; returns
    /// once `insert` is done (following and fading go on by themselves).
    func finish(insert: @escaping @MainActor () async -> Void) async {
        guard active else {
            await insert()
            return
        }
        clearTask?.cancel()
        let session = session
        if showingNotice {
            endNotice() // a hint or a warning is not text: it leaves instead of pouring into the caret
            view.setText("")
        } else {
            view.commit()
        }
        await insert()
        guard self.session == session else { return }
        // Following the caret and fading out run on their own: the next key press must not wait for Accessibility.
        Task {
            if let found = await Self.locate(Self.trackOptions), self.session == session { caretChanged(found) }
            try? await Task.sleep(for: .milliseconds(220))
            guard self.session == session else { return }
            end()
        }
    }

    /// Hides immediately (chord, error, nothing recognized).
    func cancel() {
        session += 1
        clearTask?.cancel()
        end()
    }

    // MARK: - Presentation

    private func present(_ location: CaretLocation) {
        self.location = location
        anchorPanel(at: location.rect)
        view.show(caret: viewRect(location.rect), lineHeight: location.rect.height)
        if let notice {
            // Dimmed like words that may still change: a status, not text going into the field.
            view.setText(notice, volatileCount: notice.split(whereSeparator: \.isWhitespace).count)
        }
        panel.orderFrontRegardless()
        startTracking()
    }

    private func end() {
        active = false
        trackTask?.cancel()
        trackTask = nil
        let session = session
        view.hide { [weak self] in
            guard let self, self.session == session, !self.active else { return }
            self.panel.orderOut(nil)
        }
    }

    /// Places the panel so the caret sits at `caretAnchor`, and tells the view which part of it is on screen.
    private func anchorPanel(at caret: CGRect) {
        let size = Self.regionSize
        let origin = CGPoint(x: (caret.minX - Self.caretAnchor.x).rounded(),
                             y: (caret.maxY + Self.caretAnchor.y - size.height).rounded())
        panel.setFrame(CGRect(origin: origin, size: size), display: false)
        updateAllowedArea(for: caret)
    }

    /// The screen's visible frame, narrowed horizontally to the focused field when Accessibility gives a plausible one:
    /// with no room right of the caret the bubble goes under the line inside the field instead of over its text or out
    /// across the window. Vertically the screen (a one-line field has no room below it).
    private func updateAllowedArea(for caret: CGRect) {
        let point = CGPoint(x: caret.minX, y: caret.midY)
        let screen = NSScreen.screens.first { $0.frame.contains(point) } ?? NSScreen.main
        guard var area = screen?.visibleFrame else {
            view.allowedArea = .null
            return
        }
        if let field = location?.fieldFrame {
            // The layout keeps its edge margin inside the area: widen by it, so the bubble may reach the field's edge.
            let margin = view.metrics.edgeMargin
            let minX = max(area.minX, field.minX - margin), maxX = min(area.maxX, field.maxX + margin)
            if maxX - minX >= CaretGeometry.minFieldWidth { area = CGRect(x: minX, y: area.minY, width: maxX - minX, height: area.height) }
        }
        view.allowedArea = viewRect(area)
    }

    /// AppKit global rect → the view's top-left coordinates.
    private func viewRect(_ rect: CGRect) -> CGRect {
        let frame = panel.frame
        return CGRect(x: rect.minX - frame.minX, y: frame.maxY - rect.maxY, width: rect.width, height: rect.height)
    }

    // MARK: - Tracking

    private func startTracking() {
        trackTask?.cancel()
        let session = session
        trackTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(100))
                guard !Task.isCancelled else { return }
                let found = await Self.locate(Self.trackOptions)
                guard let self, self.session == session, self.active else { return }
                self.caretChanged(found)
            }
        }
    }

    private func caretChanged(_ found: CaretLocation?) {
        guard active, let found, let current = location else { return }
        // Never trade a real caret for a guess within one dictation (Chromium momentarily loses focus info),
        // unless the user switched apps.
        if current.method.isPrecise, !found.method.isPrecise, found.pid == current.pid { return }
        let moved = abs(found.rect.minX - current.rect.minX) > 0.5 || abs(found.rect.minY - current.rect.minY) > 0.5
            || abs(found.rect.height - current.rect.height) > 0.5
        location = found
        guard moved else { return }
        var target = viewRect(found.rect)
        let region = CGRect(origin: .zero, size: Self.regionSize)
        let reach = CGRect(x: target.minX - OverlayLayout.Metrics().caretWidth / 2, y: target.minY,
                           width: OverlayLayout.Metrics().maxTextWidth + 40, height: target.height + 60)
        if OverlayLayout.needsReanchor(reach, in: region, margin: Self.glowMargin) {
            let old = panel.frame.origin
            anchorPanel(at: found.rect)
            let new = panel.frame.origin
            view.rebase(by: CGVector(dx: old.x - new.x, dy: new.y - old.y))
            target = viewRect(found.rect)
        } else {
            updateAllowedArea(for: found.rect)
        }
        view.moveCaret(to: target)
    }

    // MARK: - Locating (off the main thread: AX calls are IPC to the target app)

    private static let beginOptions = CaretLocator.Options()

    private static let trackOptions: CaretLocator.Options = {
        var options = CaretLocator.Options()
        options.allowMouseFallback = false
        options.retryAfterEnabling = nil
        return options
    }()

    private nonisolated static func locate(_ options: CaretLocator.Options) async -> CaretLocation? {
        await Task.detached(priority: .userInitiated) { CaretLocator.shared.locate(options) }.value
    }
}

/// Never key, never main: the focused app keeps typing focus while the overlay is up.
private final class OverlayPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}
