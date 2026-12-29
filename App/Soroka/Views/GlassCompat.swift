import SwiftUI

// Liquid Glass is macOS 26+. Before it (macOS 15) the buttons get the classic bordered styles: same layout and
// sizes, no motion of their own.

extension View {
    /// `.buttonStyle(.glass)` / `.glassProminent` on macOS 26+, `.bordered` / `.borderedProminent` on macOS 15.
    @ViewBuilder
    func glassButtonStyle(prominent: Bool = false) -> some View {
        if #available(macOS 26, *) {
            if prominent { buttonStyle(.glassProminent) } else { buttonStyle(.glass) }
        } else {
            if prominent { buttonStyle(.borderedProminent) } else { buttonStyle(.bordered) }
        }
    }
}
