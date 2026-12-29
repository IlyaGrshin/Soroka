import SorokaInference
import SorokaInput
import SwiftUI

/// Menu-bar apps (LSUIElement) are not activated at launch, so the onboarding window would open behind others.
/// Becoming a regular app *before* launch finishes lets the system activate it normally.
@MainActor final class AppDelegate: NSObject, NSApplicationDelegate {
    static var needsOnboardingAtLaunch = false

    func applicationWillFinishLaunching(_ notification: Notification) {
        Self.quitOtherInstances()
        if Self.needsOnboardingAtLaunch { NSApp.setActivationPolicy(.regular) }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        #if DEBUG
        PerfSnapshotSharing.startPeriodicPersist()
        #endif
        Telemetry.shared.start() // opt-in metrics: nothing is collected or sent without consent
        Telemetry.shared.offerIfNeeded(onboardingShown: Self.needsOnboardingAtLaunch)
        LaunchAtLogin.shared.start() // on by default once onboarding is completed (Release only)
        #if DEBUG
        // `open -a "Soroka Dev" --args -debugOpenSettings 1` opens Settings at launch (argument domain, nothing stored).
        if UserDefaults.standard.bool(forKey: SettingsKey.debugOpenSettings) {
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1.5))
                NSApp.setActivationPolicy(.regular)
                Self.openSettings()
            }
        }
        #endif
    }

    /// Soroka opened again while it runs (Finder, Spotlight): Settings, the way back when the menu bar icon is hidden.
    /// During onboarding the system brings its window forward instead.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        let onboarding = sender.windows.first { $0.identifier?.rawValue.hasPrefix("onboarding") == true }
        if let onboarding, onboarding.isVisible || onboarding.isMiniaturized { return true }
        Self.openSettings()
        return false
    }

    /// Without the menu bar icon SwiftUI would quit the app when its last window (Settings) closes, and as soon as the
    /// icon itself is removed.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    /// The app menu's «Настройки…» item (SwiftUI's Settings scene), as ⌘, would.
    private static func openSettings() {
        NSApp.activate()
        guard let item = NSApp.mainMenu?.items.first?.submenu?.items.first(where: { $0.keyEquivalent == "," }),
              let action = item.action else { return }
        NSApp.sendAction(action, to: item.target, from: item)
    }

    func applicationWillTerminate(_ notification: Notification) {
        #if DEBUG
        PerfSnapshotSharing.persistNow() // this launch's metrics snapshot survives the relaunch (Soroka-Dev/perf)
        #endif
        Telemetry.shared.collectNow()
    }

    /// Only one Soroka may run: two would both catch Fn, both insert text and fight over the microphone.
    /// The newest launch wins — release, Soroka Dev and pre-rename builds alike are asked to quit.
    static let bundleIDs = ["com.grshn.soroka", "com.grshn.soroka.dev", "com.soroka.app"]

    static func quitOtherInstances() {
        let me = NSRunningApplication.current
        for id in bundleIDs {
            for app in NSRunningApplication.runningApplications(withBundleIdentifier: id) where app != me {
                app.terminate()
            }
        }
    }
}

@main
struct SorokaApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var model: AppModel
    @State private var calls: CallController
    @AppStorage(SettingsKey.hideMenuBarIcon) private var hideMenuBarIcon = SettingsKey.Default.hideMenuBarIcon
    /// Onboarding opens at launch until completed, and again whenever required setup is missing.
    private let showOnboarding: Bool

    init() {
        LegacyDefaults.migrateIfNeeded() // com.soroka.app → com.grshn.soroka settings, before anything reads them
        AppMover.offerIfNeeded()         // Release outside /Applications: offer to move + relaunch
        Updates.shared.start()           // Release with a configured feed: daily Sparkle check
        #if DEBUG
        OverlayDemo.startIfEnabled() // `defaults write com.grshn.soroka.dev overlayDemo -bool YES`
        _ = DevTools.shared  // arms the developer probe before the first model load / dictation
        #endif
        _ = ModelPreparation.shared // listens to model loads from the first one
        let model = AppModel()
        // Restores the stored captions and auto-recording switches; boosts dictation's vocabulary.
        let calls = CallController(vocabulary: model.vocabulary)
        PackUpdater.shared.start(model: model, calls: calls) // background updates of installed model packs
        _model = State(initialValue: model)
        _calls = State(initialValue: calls)
        model.refreshPermissions()
        var onboarding = !UserDefaults.standard.bool(forKey: SettingsKey.onboardingCompleted) || model.setupMissing
        #if DEBUG
        // `-onboardingDebugStep N` also opens the window (otherwise the step applies only when it is open anyway).
        if UserDefaults.standard.object(forKey: SettingsKey.onboardingDebugStep) != nil { onboarding = true }
        #endif
        showOnboarding = onboarding
        AppDelegate.needsOnboardingAtLaunch = showOnboarding
    }

    var body: some Scene {
        // The binding is also written when the user ⌘-drags the icon out of the menu bar.
        MenuBarExtra(isInserted: Binding(get: { !hideMenuBarIcon }, set: { hideMenuBarIcon = !$0 })) {
            MenuBarView()
                .environment(model)
                .environment(calls)
        } label: {
            MenuBarIcon(phase: model.phase, symbol: model.menuBarSymbol)
        }
        .menuBarExtraStyle(.window)

        #if DEBUG // `Features.calls`
        Window("Звонки", id: "calls") {
            CallsView()
                .environment(calls)
                .frame(minWidth: 720, minHeight: 440)
        }
        .defaultSize(width: 1040, height: 700)
        .defaultLaunchBehavior(.suppressed)
        #endif

        Window("Настройка \(AppInfo.name)", id: "onboarding") {
            OnboardingView()
                .environment(model)
        }
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar)
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(showOnboarding ? .presented : .suppressed)

        // Settings → «Словарь…».
        Window("Словарь", id: "vocabulary") {
            VocabularyView()
                .environment(model)
                .frame(minWidth: 520, minHeight: 420)
        }
        .defaultSize(width: 600, height: 680)
        .windowStyle(.hiddenTitleBar) // Settings' look
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(.suppressed)

        #if DEBUG
        Window(Text(verbatim: "Инструменты разработчика"), id: "devtools") {
            DevToolsView()
                .frame(minWidth: 760, minHeight: 520)
        }
        .defaultSize(width: 1100, height: 820)
        .defaultLaunchBehavior(.suppressed)

        Window(Text(verbatim: "Демо диктовки"), id: "overlay-demo") {
            OverlayDemoView()
        }
        .windowResizability(.contentSize)
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(UserDefaults.standard.bool(forKey: SettingsKey.debugOpenOverlayDemo) ? .presented : .suppressed)

        // Settings → «Для разработчиков…»: the full settings tabs.
        Window(Text(verbatim: "Настройки для разработчиков"), id: "developer-settings") {
            DeveloperSettingsView()
                .environment(model)
                .environment(calls)
        }
        .windowResizability(.contentSize)
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(.suppressed)
        #endif

        Settings {
            SettingsView()
                .environment(model)
                .environment(calls)
        }
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar) // the onboarding's look
        .commands {
            CommandGroup(after: .appInfo) {
                Button("Проверить обновления…") { Updates.shared.checkForUpdates() }
                    .disabled(!Updates.shared.isAvailable)
            }
        }
    }
}
