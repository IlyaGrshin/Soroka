import CoreGraphics
import Foundation

/// SwiftUI's and `CASpringAnimation(perceptualDuration:bounce:)`'s spring, evaluated by hand for motion driven frame
/// by frame: mass 1, stiffness (2π / duration)², damping 4π (1 − bounce) / duration, starting at rest.
public struct OverlaySpring: Sendable, Equatable {
    public let duration: Double
    public let bounce: Double

    public init(duration: Double, bounce: Double) {
        self.duration = duration
        self.bounce = bounce
    }

    public var stiffness: Double { pow(2 * .pi / duration, 2) }
    public var damping: Double { 4 * .pi * (1 - bounce) / duration }

    /// How far from the start to the end at `t` seconds (overshoots past 1 with a bounce).
    public func progress(at t: Double) -> Double {
        guard t > 0 else { return 0 }
        let w0 = 2 * .pi / duration, zeta = 1 - bounce
        if zeta < 1 {
            let wd = w0 * (1 - zeta * zeta).squareRoot()
            return 1 - exp(-zeta * w0 * t) * (cos(wd * t) + zeta * w0 / wd * sin(wd * t))
        }
        return 1 - exp(-w0 * t) * (1 + w0 * t)
    }

    /// When the motion is within 0.1 % of the distance for good.
    public var settlingDuration: Double {
        let w0 = 2 * .pi / duration, zeta = 1 - bounce
        let envelope: (Double) -> Double = zeta < 1
            ? { t in exp(-zeta * w0 * t) * (1 + pow(zeta / (1 - zeta * zeta).squareRoot(), 2)).squareRoot() }
            : { t in exp(-w0 * t) * (1 + w0 * t) }
        var t = 0.0
        while t < 5, envelope(t) > 1e-3 { t += 1 / 240 }
        return t
    }
}

/// The lines of a bubble whose text flows like its field (`OverlayOutline(lines:)`), each sprung on its own: the
/// outline is built from where they are each frame, so a new line grows out of its top-left corner (the corner of the
/// line above it, or of the text before the caret) and two pieces melt together where they meet, instead of a
/// fixed-structure path morphing its blocks across the text. Lines are keyed by their index in the flow.
public struct FlowLines: Sendable {
    private struct Line: Sendable {
        var from: CGRect
        var to: CGRect
        var start: Double
        var spring: OverlaySpring?
        /// Left without words: shrinking back into its corner, dropped once there.
        var dying = false

        func rect(at time: Double) -> CGRect {
            guard let spring, isAnimating(at: time) else { return to }
            let p = CGFloat(spring.progress(at: time - start))
            return CGRect(x: from.minX + (to.minX - from.minX) * p, y: from.minY + (to.minY - from.minY) * p,
                          width: from.width + (to.width - from.width) * p, height: from.height + (to.height - from.height) * p)
        }

        func isAnimating(at time: Double) -> Bool {
            guard let spring else { return false }
            return time - start < spring.settlingDuration
        }
    }

    private var lines: [Int: Line] = [:]

    public init() {}

    public var isEmpty: Bool { lines.isEmpty }

    public mutating func removeAll() { lines.removeAll() }

    /// Springs each line to its rect (`spring` nil: there at once). A line that is new starts as a point at its
    /// top-left corner, or, `opening`, the first one as that rect (the caret the bubble opens out of); a line no longer
    /// in `targets` shrinks back into its own top-left corner.
    public mutating func set(_ targets: [(index: Int, rect: CGRect)], spring: OverlaySpring?, at time: Double, opening: CGRect? = nil) {
        var seen = Set<Int>()
        for (k, target) in targets.enumerated() {
            seen.insert(target.index)
            let from = lines[target.index]?.rect(at: time)
                ?? (k == 0 ? opening : nil)
                ?? CGRect(x: target.rect.minX, y: target.rect.minY, width: 0, height: 0)
            lines[target.index] = Line(from: from, to: target.rect, start: time, spring: spring)
        }
        for (index, line) in lines where !seen.contains(index) && !line.dying {
            let now = line.rect(at: time)
            lines[index] = Line(from: now, to: CGRect(x: now.minX, y: now.minY, width: 0, height: 0), start: time,
                                spring: spring, dying: true)
        }
    }

    /// The lines where they are at `time`, top to bottom; points (new or gone lines at their corner) are left out.
    /// Drops the lines that have finished shrinking away.
    public mutating func rects(at time: Double) -> [CGRect] {
        lines = lines.filter { !$0.value.dying || $0.value.isAnimating(at: time) }
        return lines.keys.sorted().compactMap { index in
            let rect = lines[index]!.rect(at: time)
            return rect.width > 0.25 && rect.height > 0.25 ? rect : nil
        }
    }

    public func isAnimating(at time: Double) -> Bool { lines.values.contains { $0.isAnimating(at: time) } }

    /// Shifts every line (the overlay window moved), in flight or not.
    public mutating func offset(dx: CGFloat, dy: CGFloat) {
        for index in lines.keys {
            lines[index]!.from = lines[index]!.from.offsetBy(dx: dx, dy: dy)
            lines[index]!.to = lines[index]!.to.offsetBy(dx: dx, dy: dy)
        }
    }
}
