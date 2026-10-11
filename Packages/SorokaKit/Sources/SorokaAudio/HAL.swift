import CoreAudio
import Foundation
import os

/// Reads of global (scope global, element main) Core Audio HAL properties.
enum HAL {
    /// Reads a fixed-size property of `object` into `value`.
    static func status<T: BitwiseCopyable>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ value: inout T) -> OSStatus {
        var size = UInt32(MemoryLayout<T>.size)
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value)
    }

    static func get<T: BitwiseCopyable>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ value: inout T) -> Bool {
        status(object, selector, &value) == noErr
    }

    /// A `CFString` property (the caller owns it: taken retained).
    static func string(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr, let value else { return nil }
        return value.takeRetainedValue() as String
    }
}

/// A HAL property listener (block form) on `object`, removed by `cancel()` (idempotent, any thread) or deinit. The
/// handler runs on `queue`, never on the real-time thread. Removal needs the very block and queue that were added.
final class HALPropertyListener: AudioListenerToken, @unchecked Sendable {
    private let object: AudioObjectID
    private let address: AudioObjectPropertyAddress
    private let queue: DispatchQueue
    private let block: AudioObjectPropertyListenerBlock
    private let removed = OSAllocatedUnfairLock(initialState: false)

    /// nil if the listener could not be added.
    init?(object: AudioObjectID, selector: AudioObjectPropertySelector, queue: DispatchQueue,
          handler: @escaping @Sendable () -> Void) {
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        let block: AudioObjectPropertyListenerBlock = { _, _ in handler() }
        guard AudioObjectAddPropertyListenerBlock(object, &address, queue, block) == noErr else { return nil }
        self.object = object
        self.address = address
        self.queue = queue
        self.block = block
    }

    func cancel() {
        guard removed.withLock({ removed in defer { removed = true }; return !removed }) else { return }
        var address = address
        // A process object that already went away returns an error: nothing left to remove.
        _ = AudioObjectRemovePropertyListenerBlock(object, &address, queue, block)
    }

    deinit { cancel() }
}
