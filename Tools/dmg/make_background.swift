// DMG window background: 640×400 pt (+ @2x), one still frame of the onboarding's night sky
// (App/Soroka/Views/OnboardingBackground.metal, ported to the CPU) and a white arrow from the app to Applications.
// No text: the arrow says it.
// usage: swift Tools/dmg/make_background.swift Tools/dmg   → background.png, background@2x.png
// Tools/release.sh combines them into one HiDPI background.tiff (tiffutil). Icon centres (from the top-left):
// app (160, 190), Applications (480, 190) — keep in sync with Tools/dmg/layout.applescript.
import AppKit

let out = URL(filePath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".", directoryHint: .isDirectory)
let size = CGSize(width: 640, height: 400)
/// Shader time of the frame: picked for clouds that stay clear of the icons.
let frameTime: Float = 40

// MARK: - Sky (same math as `sorokaStreaks`, light-mode variant)

func fract(_ x: Float) -> Float { x - x.rounded(.down) }
func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
func mix(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> { a + (b - a) * t }
func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
    let t = min(max((x - e0) / (e1 - e0), 0), 1)
    return t * t * (3 - 2 * t)
}

func hash21(_ point: SIMD2<Float>) -> Float {
    var p = SIMD2(fract(point.x * 123.34), fract(point.y * 456.21))
    let d = p.x * (p.x + 45.32) + p.y * (p.y + 45.32)
    p += SIMD2(repeating: d)
    return fract(p.x * p.y)
}

func noise(_ p: SIMD2<Float>) -> Float {
    let i = SIMD2(p.x.rounded(.down), p.y.rounded(.down)), f = p - i
    let u = f * f * f * (f * (f * 6 - 15) + 10)
    return mix(mix(hash21(i), hash21(i + SIMD2(1, 0)), u.x),
               mix(hash21(i + SIMD2(0, 1)), hash21(i + SIMD2(1, 1)), u.x), u.y)
}

func fbm(_ point: SIMD2<Float>) -> Float {
    var p = point, v: Float = 0, a: Float = 0.5
    for _ in 0..<3 {
        v += a * noise(p)
        p = p * 2.03 + SIMD2(17, 9)
        a *= 0.5
    }
    return v
}

/// `position` in pixels from the top-left, `size` in pixels.
func sky(_ position: SIMD2<Float>, _ size: SIMD2<Float>) -> SIMD3<Float> {
    let uv = position / size.y
    let t = frameTime * 0.03
    let h = min(max(uv.y * 0.8 + (1 - position.x / size.x) * 0.35, 0), 1)
    var c = mix(SIMD3<Float>(0.05, 0.11, 0.30), SIMD3<Float>(0.20, 0.33, 0.62), h)

    let angle: Float = 0.38
    let q = SIMD2(cos(angle) * uv.x - sin(angle) * uv.y, sin(angle) * uv.x + cos(angle) * uv.y)
    let warp = fbm(SIMD2(q.x * 0.9 - t, q.y * 1.4 + t * 0.6))
    let s = SIMD2(q.x * 0.95 - t * 2, q.y * 2.3 + warp * 0.35)
    let wisps = fbm(s) * 0.75 + fbm(s * SIMD2(1.4, 1.6) + SIMD2(t, 5.3)) * 0.25
    let cloud = smoothstep(0.33, 0.68, wisps)
    let s2 = SIMD2(q.x * 0.35 - t * 1.1, q.y * 2 - warp * 0.8 + 9)
    let haze = smoothstep(0.40, 0.85, fbm(s2))

    c = mix(c, SIMD3<Float>(0.42, 0.52, 0.78), haze * 0.12)
    c = mix(c, SIMD3<Float>(0.70, 0.78, 0.95), cloud * 0.55)
    c = mix(c, c * 1.12, 0.5)
    c += SIMD3(repeating: (hash21(SIMD2(position.x.rounded(.down), position.y.rounded(.down))) - 0.5) * 0.015)
    return c
}

// MARK: - Render

func render(scale: CGFloat) -> Data {
    let w = Int(size.width * scale), h = Int(size.height * scale)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = size
    let pixels = rep.bitmapData!, stride = rep.bytesPerRow
    let pixelSize = SIMD2(Float(w), Float(h))
    for y in 0..<h {
        for x in 0..<w {
            // uv is normalized by the height, so @1x and @2x show the same sky; the grain is per pixel.
            let c = sky(SIMD2(Float(x), Float(y)), pixelSize)
            let o = y * stride + x * 4
            pixels[o] = UInt8(min(max(c.x, 0), 1) * 255 + 0.5)
            pixels[o + 1] = UInt8(min(max(c.y, 0), 1) * 255 + 0.5)
            pixels[o + 2] = UInt8(min(max(c.z, 0), 1) * 255 + 0.5)
            pixels[o + 3] = 255
        }
    }

    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    // Arrow between the icons (AppKit origin is bottom-left; icon centre y = 190 from the top).
    let y: CGFloat = size.height - 190
    NSColor(white: 1, alpha: 0.75).setStroke()
    let arrow = NSBezierPath()
    arrow.move(to: CGPoint(x: 250, y: y))
    arrow.line(to: CGPoint(x: 386, y: y))
    arrow.move(to: CGPoint(x: 370, y: y + 16))
    arrow.line(to: CGPoint(x: 388, y: y))
    arrow.line(to: CGPoint(x: 370, y: y - 16))
    arrow.lineWidth = 6
    arrow.lineCapStyle = .round
    arrow.lineJoinStyle = .round
    arrow.stroke()
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

try render(scale: 1).write(to: out.appending(path: "background.png"))
try render(scale: 2).write(to: out.appending(path: "background@2x.png"))
print("wrote \(out.path(percentEncoded: false))background.png, background@2x.png")
