import SwiftUI

@main
struct SorokaApp: App {
    @State private var model: AppModel
    @State private var calls: CallController
    /// Onboarding opens at launch until completed, and again whenever required setup is missing.
    private let showOnboarding: Bool

    init() {
        OverlayDemo.startIfEnabled() // `defaults write com.soroka.app overlayDemo -bool YES`
        let model = AppModel()
        let calls = CallController()
        calls.captionsEnabled = UserDefaults.standard.bool(forKey: SettingsKey.captionsEnabled)
        _model = State(initialValue: model)
        _calls = State(initialValue: calls)
        let setupMissing = Permissions.microphone != .granted || !Permissions.inputMonitoring
            || !Permissions.accessibility || !ModelPack.hasDictationModel
        showOnboarding = !UserDefaults.standard.bool(forKey: SettingsKey.onboardingCompleted) || setupMissing
    }

    var body: some Scene {
        MenuBarExtra {
            MenuBarView()
                .environment(model)
                .environment(calls)
        } label: {
            MenuBarIcon(phase: model.phase, symbol: model.menuBarSymbol)
        }
        .menuBarExtraStyle(.window)

        Window("Звонки", id: "calls") {
            CallsView()
                .environment(calls)
                .frame(minWidth: 720, minHeight: 440)
        }
        .defaultSize(width: 1040, height: 700)
        .defaultLaunchBehavior(.suppressed)

        Window("Настройка Soroka", id: "onboarding") {
            OnboardingView()
                .environment(model)
        }
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar)
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(showOnboarding ? .presented : .suppressed)

        Settings {
            SettingsView()
                .environment(model)
                .environment(calls)
        }
    }
}
