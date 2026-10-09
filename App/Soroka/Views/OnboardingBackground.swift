import SwiftUI

/// Experimental animated Metal background for onboarding (`OnboardingBackground.metal`).
struct OnboardingBackground: View {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// Not the key window (the user is in System Settings granting a permission): the clouds hold still, so the
    /// window costs nothing to redraw.
    @Environment(\.controlActiveState) private var activeState
    /// Survives re-renders (a page change rebuilds this view) and never jumps: see `ShaderClock`.
    @State private var clock = ShaderClock()

    var body: some View {
        // 30 fps is plenty for clouds this slow and costs a quarter of a 120 Hz display's frames.
        TimelineView(.animation(minimumInterval: 1.0 / 30, paused: reduceMotion || activeState != .key)) { context in
            let time = Float(clock.tick(context.date))
            GeometryReader { proxy in
                Rectangle()
                    .colorEffect(ShaderLibrary.sorokaStreaks(.float2(proxy.size), .float(time),
                                                             .float(colorScheme == .dark ? 1 : 0)))
            }
        }
        .ignoresSafeArea()
    }
}

/// Shader time that only moves forward in small steps: after the window sat idle (frames throttled or paused) the
/// clouds carry on from where they were instead of racing to catch up.
private final class ShaderClock {
    private var last: Date?
    private var elapsed: Double = 0

    func tick(_ now: Date) -> Double {
        if let last { elapsed += min(max(now.timeIntervalSince(last), 0), 1.0 / 20) }
        last = now
        return elapsed
    }
}
