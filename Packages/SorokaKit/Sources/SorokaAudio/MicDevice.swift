import AudioToolbox
import CoreAudio
import Foundation

/// The input device a microphone graph was built for: the default input and its nominal sample rate. A graph whose
/// signature no longer matches the system's is stale (AirPods connected, a USB mic plugged in, the default input
/// changed in System Settings, the device switched rate).
public struct MicDeviceSignature: Equatable, Sendable {
    public var device: AudioDeviceID
    public var sampleRate: Double

    public init(device: AudioDeviceID, sampleRate: Double) {
        self.device = device
        self.sampleRate = sampleRate
    }
}

/// What a device change means for the microphone graph (pure, unit-tested; `MicSource` executes it under its lock).
public enum MicDevicePlan {
    public enum Action: Equatable, Sendable {
        /// The graph still matches the device.
        case none
        /// Rebuild before the next capture (idle; cheap, but not worth doing now).
        case markStale
        /// Idle: tear the graph down and build it for the current device now (the next capture starts at full speed).
        case rebuild
        /// Mid-capture: rebuild on the current device and keep feeding the same stream.
        case rebuildAndResume
        /// Mid-capture with no input device left: deliver what was captured and finish the stream.
        case endCapture
    }

    /// - Parameters:
    ///   - built: the graph's device (nil: no graph, the next capture builds one anyway).
    ///   - current: the system's default input now (nil: no input device).
    ///   - inputRunning: whether the graph's IO is running (a configuration change stops AVAudioEngine).
    ///   - alwaysOn: `keepWarm == nil`, the input should be running even between captures.
    ///   - reconfigured: the graph's own unit reported a configuration change (not just the default device).
    public static func action(built: MicDeviceSignature?, current: MicDeviceSignature?, capturing: Bool,
                              inputRunning: Bool, alwaysOn: Bool, reconfigured: Bool) -> Action {
        guard let built else { return .none }
        if capturing {
            guard current != nil else { return .endCapture }
            return current != built || !inputRunning ? .rebuildAndResume : .none
        }
        guard current != nil else { return .markStale }
        if current != built { return .rebuild }
        if alwaysOn && !inputRunning { return .rebuild }
        return reconfigured ? .markStale : .none
    }
}

/// HAL queries for the default input device.
public enum MicHAL {
    public static func defaultInputDevice() -> AudioDeviceID? {
        var device = AudioDeviceID(0)
        guard get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice, &device),
              device != kAudioObjectUnknown else { return nil }
        return device
    }

    public static func nominalSampleRate(_ device: AudioDeviceID) -> Double? {
        var rate = Float64(0)
        guard get(device, kAudioDevicePropertyNominalSampleRate, &rate), rate > 0 else { return nil }
        return rate
    }

    /// The default input and its rate now (nil: no input device).
    public static func currentSignature() -> MicDeviceSignature? {
        guard let device = defaultInputDevice(), let rate = nominalSampleRate(device) else { return nil }
        return MicDeviceSignature(device: device, sampleRate: rate)
    }

    /// IO running on `device` in any process (the menu-bar microphone indicator follows the input's).
    public static func isRunningSomewhere(_ device: AudioDeviceID) -> Bool {
        var running = UInt32(0)
        return get(device, kAudioDevicePropertyDeviceIsRunningSomewhere, &running) && running != 0
    }

    public static func defaultOutputDevice() -> AudioDeviceID? {
        var device = AudioDeviceID(0)
        guard get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice, &device),
              device != kAudioObjectUnknown else { return nil }
        return device
    }

    static func get<T: BitwiseCopyable>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ value: inout T) -> Bool {
        var size = UInt32(MemoryLayout<T>.size)
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr
    }
}

/// A HAL property listener (block form) on `object`, removed by `cancel()` (or deinit). The handler runs on a private
/// serial queue, never on the real-time thread.
final class HALPropertyListener: @unchecked Sendable {
    private let object: AudioObjectID
    private var address: AudioObjectPropertyAddress
    private let queue: DispatchQueue
    private let block: AudioObjectPropertyListenerBlock
    private var active: Bool

    init?(object: AudioObjectID, selector: AudioObjectPropertySelector, handler: @escaping @Sendable () -> Void) {
        self.object = object
        address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                             mElement: kAudioObjectPropertyElementMain)
        queue = DispatchQueue(label: "com.grshn.soroka.mic.device")
        block = { _, _ in handler() }
        active = AudioObjectAddPropertyListenerBlock(object, &address, queue, block) == noErr
        if !active { return nil }
    }

    func cancel() {
        guard active else { return }
        active = false
        AudioObjectRemovePropertyListenerBlock(object, &address, queue, block)
    }

    deinit { cancel() }
}
