import CoreGraphics
import QuartzCore
import Testing
@testable import SorokaInput

/// The flowing bubble's lines, each on its own spring (`FlowLines`), and the spring they use (`OverlaySpring`).
@Suite struct FlowLinesTests {
    @Test func springIsCoreAnimations() {
        for (duration, bounce) in [(0.3, 0.0), (0.5, 0.2), (0.42, 0.18)] {
            let ours = OverlaySpring(duration: duration, bounce: bounce)
            let theirs = CASpringAnimation(perceptualDuration: duration, bounce: bounce)
            #expect(abs(ours.stiffness - Double(theirs.stiffness)) < 0.01 * ours.stiffness)
            #expect(abs(ours.damping - Double(theirs.damping)) < 0.01 * ours.damping)
        }
    }

    @Test func springGoesFromStartToEnd() {
        let grow = OverlaySpring(duration: 0.3, bounce: 0)
        #expect(grow.progress(at: 0) == 0)
        #expect(abs(grow.progress(at: grow.settlingDuration) - 1) < 1e-3)
        // No bounce: never past the end.
        #expect(stride(from: 0.0, to: 1, by: 0.01).allSatisfy { grow.progress(at: $0) <= 1 })
        let expand = OverlaySpring(duration: 0.5, bounce: 0.2)
        #expect(stride(from: 0.0, to: 1, by: 0.01).contains { expand.progress(at: $0) > 1 })
    }

    @Test func bubbleOpensOutOfTheCaret() {
        var lines = FlowLines()
        let caret = CGRect(x: 198, y: 10, width: 3.5, height: 24)
        let line = CGRect(x: 192, y: 5, width: 120, height: 33)
        lines.set([(0, line)], spring: OverlaySpring(duration: 0.5, bounce: 0.2), at: 10, opening: caret)
        #expect(lines.rects(at: 10) == [caret])
        #expect(lines.rects(at: 12) == [line])
    }

    @Test func newLineGrowsOutOfItsCorner() {
        var lines = FlowLines()
        let spring = OverlaySpring(duration: 0.3, bounce: 0)
        let head = CGRect(x: 192, y: 5, width: 200, height: 33)
        lines.set([(0, head)], spring: nil, at: 0)
        let next = CGRect(x: -8, y: 38, width: 90, height: 33)
        lines.set([(0, head), (1, next)], spring: spring, at: 1)
        #expect(lines.rects(at: 1) == [head]) // a point at its corner is not drawn yet
        let growing = lines.rects(at: 1.08)[1]
        #expect(growing.origin == next.origin) // anchored at the corner, not sliding in from elsewhere
        #expect(growing.width > 0 && growing.width < next.width)
        #expect(lines.rects(at: 2)[1] == next)
    }

    @Test func lineWithoutWordsShrinksAway() {
        var lines = FlowLines()
        let spring = OverlaySpring(duration: 0.3, bounce: 0)
        let a = CGRect(x: 0, y: 0, width: 200, height: 33), b = CGRect(x: 0, y: 33, width: 60, height: 33)
        lines.set([(0, a), (1, b)], spring: nil, at: 0)
        lines.set([(0, a)], spring: spring, at: 1)
        #expect(lines.rects(at: 1.05).count == 2)
        #expect(lines.isAnimating(at: 1.05))
        #expect(lines.rects(at: 2) == [a])
        #expect(!lines.isAnimating(at: 2))
    }

    @Test func outlineCanBeEitherFormWhileOneBecomesTheOther() {
        let head = CGRect(x: 200, y: 10, width: 200, height: 32)
        let short = [head, CGRect(x: 0, y: 42, width: 120, height: 32)]
        #expect(!OverlayOutline(lines: short, radius: 14, lineRadius: 16).merged)
        #expect(OverlayOutline(lines: short, radius: 14, lineRadius: 16, merged: true).merged)
        let long = [head, CGRect(x: 0, y: 42, width: 300, height: 32)]
        #expect(!OverlayOutline(lines: long, radius: 14, lineRadius: 16, merged: false).merged)
    }
}
