import CoreGraphics
import Testing
@testable import SorokaInput

@Suite struct DictationKeyTests {
    /// Right ⌥ down: generic Option flag + device bit NX_DEVICERALTKEYMASK (0x40).
    let rightOptionDown = CGEventFlags(rawValue: CGEventFlags.maskAlternate.rawValue | 0x40 | 0x100)
    /// Left ⌥ down only: NX_DEVICELALTKEYMASK (0x20).
    let leftOptionDown = CGEventFlags(rawValue: CGEventFlags.maskAlternate.rawValue | 0x20 | 0x100)

    @Test func rightOptionPressAndRelease() {
        #expect(DictationKey.rightOption.isDown(keyCode: 61, flags: rightOptionDown) == true)
        #expect(DictationKey.rightOption.isDown(keyCode: 61, flags: CGEventFlags(rawValue: 0x100)) == false)
    }

    @Test func rightOptionReleasedWhileLeftHeld() {
        // Left ⌥ still down keeps the generic Option flag; the device bit says the right one went up.
        #expect(DictationKey.rightOption.isDown(keyCode: 61, flags: leftOptionDown) == false)
    }

    @Test func otherKeysAreIgnored() {
        #expect(DictationKey.rightOption.isDown(keyCode: 58, flags: leftOptionDown) == nil) // left ⌥
        #expect(DictationKey.rightOption.isDown(keyCode: 63, flags: .maskSecondaryFn) == nil)
        #expect(DictationKey.fn.isDown(keyCode: 61, flags: rightOptionDown) == nil)
    }

    @Test func fnUsesSecondaryFnFlag() {
        #expect(DictationKey.fn.isDown(keyCode: 63, flags: .maskSecondaryFn) == true)
        #expect(DictationKey.fn.isDown(keyCode: 63, flags: []) == false)
    }

    @Test func rightCommand() {
        let down = CGEventFlags(rawValue: CGEventFlags.maskCommand.rawValue | 0x10 | 0x100)
        #expect(DictationKey.rightCommand.isDown(keyCode: 54, flags: down) == true)
        #expect(DictationKey.rightCommand.isDown(keyCode: 54, flags: CGEventFlags(rawValue: CGEventFlags.maskCommand.rawValue | 0x08)) == false)
    }

    @Test func onlyFnNeedsInputMonitoring() {
        #expect(DictationKey.fn.needsInputMonitoring)
        #expect(!DictationKey.rightOption.needsInputMonitoring)
        #expect(!DictationKey.rightCommand.needsInputMonitoring)
    }
}
