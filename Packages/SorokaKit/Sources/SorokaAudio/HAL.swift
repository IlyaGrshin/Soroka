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
final class HALPropertyListener: @unchecked Sendable {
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
        // An object that already went away returns an error: nothing left to remove.
        _ = AudioObjectRemovePropertyListenerBlock(object, &address, queue, block)
    }

    deinit { cancel() }
}

/// Core Audio's processes: which play and which record (`OutputDucker` leaves the volume alone during a call).
enum AudioProcesses {
    static func objects() -> [AudioObjectID] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyProcessObjectList,
                                                 mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr else { return [] }
        var objects = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &objects) == noErr else { return [] }
        return objects
    }

    static func isRunningInput(_ object: AudioObjectID) -> Bool {
        var value: UInt32 = 0
        return HAL.get(object, kAudioProcessPropertyIsRunningInput, &value) && value != 0
    }

    static func isRunningOutput(_ object: AudioObjectID) -> Bool {
        var value: UInt32 = 0
        return HAL.get(object, kAudioProcessPropertyIsRunningOutput, &value) && value != 0
    }

    static func pid(_ object: AudioObjectID) -> pid_t {
        var value: pid_t = 0
        _ = HAL.get(object, kAudioProcessPropertyPID, &value)
        return value
    }
}
