// On-demand enable (private fast path) → select → client connected, broken down; N rounds.
import AppKit
import Carbon
import Foundation
func src(_ id: String) -> TISInputSource? {
    (TISCreateInputSourceList([kTISPropertyInputSourceID as String: id] as CFDictionary, true)?.takeRetainedValue() as? [TISInputSource])?.first
}
typealias EnableWithOptions = @convention(c) (TISInputSource, UInt32) -> OSStatus
let enable = unsafeBitCast(dlsym(UnsafeMutableRawPointer(bitPattern: -2), "TISEnableInputSourceWithOptions")!, to: EnableWithOptions.self)
let ime = src("com.grshn.inputmethod.SorokaSpike")!
let rounds = Int(CommandLine.arguments.dropFirst().first ?? "8") ?? 8
var activatedAt: Date?
let center = DistributedNotificationCenter.default()
let token = center.addObserver(forName: .init("com.grshn.spike.activated"), object: nil, queue: nil) { _ in if activatedAt == nil { activatedAt = Date() } }
func ms(_ a: Date, _ b: Date) -> Int { Int(b.timeIntervalSince(a) * 1000) }
var totals: [Int] = []
let kick = CommandLine.arguments.contains("kick")
let gap = Double(CommandLine.arguments.dropFirst(3).first ?? "0.8") ?? 0.8
let delay = Double(CommandLine.arguments.dropFirst(2).first ?? "0") ?? 0
if delay > 0 { print("put the cursor into a text field, starting in \(delay) s…"); Thread.sleep(forTimeInterval: delay) }
print("front:", NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "?")
for round in 1...rounds {
    activatedAt = nil
    let previous = TISCopyCurrentKeyboardInputSource().takeRetainedValue()
    let t0 = Date()
    _ = enable(ime, 2)
    let t1 = Date()
    var s = TISSelectInputSource(ime)
    while s != noErr, Date().timeIntervalSince(t0) < 3 { RunLoop.main.run(until: Date().addingTimeInterval(0.002)); s = TISSelectInputSource(ime) }
    let t2 = Date()
    var kicks = 0
    while activatedAt == nil, Date().timeIntervalSince(t0) < 1.5 {
        RunLoop.main.run(until: Date().addingTimeInterval(0.001))
        // Not connected 60 ms after the last select: the app saw the selection before the enabling. Select again.
        if activatedAt == nil, kick, Date().timeIntervalSince(t2) > 0.06 * Double(kicks + 1), kicks < 5 {
            TISSelectInputSource(previous); TISSelectInputSource(ime); kicks += 1
        }
    }
    if kicks > 0 { print("   kicks: \(kicks)") }
    let t3 = activatedAt ?? Date()
    let cur = TISCopyCurrentKeyboardInputSource().takeRetainedValue()
    let curID = Unmanaged<CFString>.fromOpaque(TISGetInputSourceProperty(cur, kTISPropertyInputSourceID)).takeUnretainedValue() as String
    let isEnabled = TISGetInputSourceProperty(ime, kTISPropertyInputSourceIsEnabled).map { Unmanaged<CFBoolean>.fromOpaque($0).takeUnretainedValue() == kCFBooleanTrue } ?? false
    if activatedAt == nil { print("   timeout state: current=\(curID) enabled=\(isEnabled)") }
    print("round \(round): enable \(ms(t0, t1)) ms, select \(ms(t1, t2)) ms, connect \(activatedAt == nil ? "TIMEOUT" : "\(ms(t2, t3)) ms"), total \(ms(t0, t3)) ms")
    if activatedAt != nil { totals.append(ms(t0, t3)) }
    TISSelectInputSource(previous)
    TISDisableInputSource(ime)
    RunLoop.main.run(until: Date().addingTimeInterval(gap))
}
totals.sort()
if !totals.isEmpty { print("total ms: min \(totals.first!) median \(totals[totals.count / 2]) max \(totals.last!)") }
center.removeObserver(token)
