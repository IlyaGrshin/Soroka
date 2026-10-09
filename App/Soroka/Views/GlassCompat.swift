import AppKit
import SwiftUI

// Liquid Glass is macOS 26+. Before it (macOS 15) the same shapes get a material and the buttons the classic bordered
// styles: same layout and sizes, no motion of their own.

extension View {
    /// `glassEffect(.regular, in: shape)` on macOS 26+; on macOS 15 a material in the same shape with a hairline edge.
    /// `floating`: the view is the whole content of a transparent panel (nothing in the window to blur), so the
    /// fallback blurs what is behind the window instead.
    @ViewBuilder
    func glassBackground(in shape: some Shape, floating: Bool = false) -> some View {
        if #available(macOS 26, *) {
            glassEffect(.regular, in: shape)
        } else if floating {
            background(BehindWindowMaterial().clipShape(shape))
                .overlay(shape.stroke(Color.primary.opacity(0.1), lineWidth: 0.5))
        } else {
            background(.regularMaterial, in: shape)
                .overlay(shape.stroke(Color.primary.opacity(0.1), lineWidth: 0.5))
        }
    }

    /// `.buttonStyle(.glass)` / `.glassProminent` on macOS 26+, `.bordered` / `.borderedProminent` on macOS 15.
    @ViewBuilder
    func glassButtonStyle(prominent: Bool = false) -> some View {
        if #available(macOS 26, *) {
            if prominent { buttonStyle(.glassProminent) } else { buttonStyle(.glass) }
        } else {
            if prominent { buttonStyle(.borderedProminent) } else { buttonStyle(.bordered) }
        }
    }

    /// A bar pinned to the bottom of a scroll view: `safeAreaBar` on macOS 26+ (the scroll edge effect blurs the
    /// content under it); on macOS 15 a `safeAreaInset` on the window background, so content never shows through.
    @ViewBuilder
    func bottomBar(@ViewBuilder _ bar: () -> some View) -> some View {
        if #available(macOS 26, *) {
            safeAreaBar(edge: .bottom, spacing: 0, content: bar)
        } else {
            safeAreaInset(edge: .bottom, spacing: 0) { bar().background(.background) }
        }
    }

    /// `scrollEdgeEffectStyle(.soft, for: edges)` on macOS 26+; macOS 15 has no scroll edge effect (plain edge).
    @ViewBuilder
    func softScrollEdge(_ edges: Edge.Set) -> some View {
        if #available(macOS 26, *) {
            scrollEdgeEffectStyle(.soft, for: edges)
        } else {
            self
        }
    }
}

/// Popover material blurring what is behind the window (macOS 15 stand-in for glass on transparent panels).
private struct BehindWindowMaterial: NSViewRepresentable {
    func makeNSView(context: Context) -> NSVisualEffectView { makeBehindWindowEffect() }
    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {}
}

@MainActor
private func makeBehindWindowEffect() -> NSVisualEffectView {
    let effect = NSVisualEffectView()
    effect.material = .popover
    effect.blendingMode = .behindWindow
    effect.state = .active
    return effect
}

/// Background view of a floating panel: `NSGlassEffectView` on macOS 26+, an `NSVisualEffectView` (popover material,
/// blurred behind the window) with the same corner radius on macOS 15. `content` fills it edge to edge.
@MainActor
func makeGlassPanelBackground(cornerRadius: CGFloat, content: NSView) -> NSView {
    let container: NSView
    if #available(macOS 26, *) {
        let glass = NSGlassEffectView()
        glass.cornerRadius = cornerRadius
        glass.contentView = content
        container = glass
    } else {
        let effect = makeBehindWindowEffect()
        effect.wantsLayer = true
        effect.layer?.cornerRadius = cornerRadius
        effect.layer?.cornerCurve = .continuous
        effect.layer?.masksToBounds = true
        effect.addSubview(content)
        container = effect
    }
    content.translatesAutoresizingMaskIntoConstraints = false
    NSLayoutConstraint.activate([
        content.leadingAnchor.constraint(equalTo: container.leadingAnchor),
        content.trailingAnchor.constraint(equalTo: container.trailingAnchor),
        content.topAnchor.constraint(equalTo: container.topAnchor),
        content.bottomAnchor.constraint(equalTo: container.bottomAnchor),
    ])
    return container
}
