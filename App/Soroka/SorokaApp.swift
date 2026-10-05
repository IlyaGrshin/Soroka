import SwiftUI

@main
struct SorokaApp: App {
    @State private var model = AppModel()
    @State private var calls = CallController()

    var body: some Scene {
        MenuBarExtra {
            MenuBarView()
                .environment(model)
                .environment(calls)
        } label: {
            Image(systemName: model.menuBarSymbol)
        }
        .menuBarExtraStyle(.window)

        Window("Soroka", id: "main") {
            MainView()
                .environment(model)
                .environment(calls)
                .frame(minWidth: 640, minHeight: 440)
        }
        .defaultLaunchBehavior(.suppressed)
    }
}
