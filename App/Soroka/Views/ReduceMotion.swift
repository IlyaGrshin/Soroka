import AppKit
import SwiftUI

/// Less motion: macOS «Уменьшить движение» is on, or Soroka's «Анимация» is off (Settings → Диктовка, for people who
/// want a still caret overlay without changing the whole system). Views read `@ReduceMotion` in place of
/// `\.accessibilityReduceMotion`; AppKit code reads `ReduceMotion.isOn`.
@propertyWrapper
struct ReduceMotion: DynamicProperty {
    @Environment(\.accessibilityReduceMotion) private var system
    @AppStorage(SettingsKey.animation) private var animation = SettingsKey.Default.animation

    init() {}

    var wrappedValue: Bool { system || !animation }

    static var isOn: Bool {
        NSWorkspace.shared.accessibilityDisplayShouldReduceMotion || !UserDefaults.standard.bool(forKey: SettingsKey.animation)
    }
}
