import AudioToolbox
import CoreAudio
import Foundation
import IOKit

/// The input device a microphone graph was built for: the default input and its nominal sample rate. A graph whose
/// signature no longer matches the system's is stale (AirPods connected, a USB mic plugged in, the default input
/// changed in System Settings, the device switched rate).
public struct MicDeviceSignature: Equatable, Sendable {
    public var device: AudioDeviceID
    public var sampleRate: Double
    /// A Bluetooth headset: its first buffer comes only after it switches to the headset profile (seconds).
    public var bluetooth: Bool

    public init(device: AudioDeviceID, sampleRate: Double, bluetooth: Bool = false) {
        self.device = device
        self.sampleRate = sampleRate
        self.bluetooth = bluetooth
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

/// Why an input delivers only zeros (`MicSource.onDigitalSilence`): what the user can fix.
public enum MicSilenceCause: Sendable, Equatable {
    /// The device's input is muted (a mute switch, Audio MIDI Setup, another app).
    case muted
    /// Its input volume is at zero (System Settings → Sound → Input).
    case volumeZero
    /// The Mac's own microphone with the lid closed: disconnected in hardware.
    case lidClosed
    /// None of the above: no microphone permission, a virtual device sending nothing, a broken device.
    case unknown
}

/// HAL queries for the default input device.
public enum MicHAL {
    public static func defaultInputDevice() -> AudioDeviceID? {
        var device = AudioDeviceID(0)
        guard HAL.get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice, &device),
              device != kAudioObjectUnknown else { return nil }
        return device
    }

    public static func nominalSampleRate(_ device: AudioDeviceID) -> Double? {
        var rate = Float64(0)
        guard HAL.get(device, kAudioDevicePropertyNominalSampleRate, &rate), rate > 0 else { return nil }
        return rate
    }

    /// The input to record from and its rate now (nil: no input device): the default input, or with `preferBuiltIn`
    /// the Mac's own microphone while the default is a Bluetooth headset (unless the lid is closed). A headset's
    /// microphone switches it from its music profile to the headset one: playback stutters and turns to phone
    /// quality, and the first buffer takes up to seconds (AirPods Pro: 0.7–3.4 s, 2026-10-21, plan.md).
    public static func currentSignature(preferBuiltIn: Bool = false) -> MicDeviceSignature? {
        guard var device = defaultInputDevice() else { return nil }
        if preferBuiltIn, isBluetooth(device), !lidClosed(), let builtIn = builtInInputDevice() { device = builtIn }
        guard let rate = nominalSampleRate(device) else { return nil }
        return MicDeviceSignature(device: device, sampleRate: rate, bluetooth: isBluetooth(device))
    }

    static func transportType(_ device: AudioDeviceID) -> UInt32? {
        var transport = UInt32(0)
        return HAL.get(device, kAudioDevicePropertyTransportType, &transport) ? transport : nil
    }

    static func isBluetooth(_ device: AudioDeviceID) -> Bool {
        let transport = transportType(device)
        return transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE
    }

    /// The Mac's own microphone (built-in transport with input streams), if it has one.
    static func builtInInputDevice() -> AudioDeviceID? {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        let system = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr else { return nil }
        var devices = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(system, &address, 0, nil, &size, &devices) == noErr else { return nil }
        return devices.first { transportType($0) == kAudioDeviceTransportTypeBuiltIn && hasInput($0) }
    }

    static func hasInput(_ device: AudioDeviceID) -> Bool {
        var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioDevicePropertyScopeInput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        return AudioObjectGetPropertyDataSize(device, &address, 0, nil, &size) == noErr && size > 0
    }

    /// A MacBook's lid is closed: its built-in microphone is disconnected in hardware and records silence.
    static func lidClosed() -> Bool {
        let root = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOPMrootDomain"))
        guard root != 0 else { return false }
        defer { IOObjectRelease(root) }
        let value = IORegistryEntryCreateCFProperty(root, "AppleClamshellState" as CFString, kCFAllocatorDefault, 0)
        return (value?.takeRetainedValue() as? Bool) ?? false
    }

    /// Why `device` records only zeros, as far as the HAL tells.
    public static func silenceCause(_ device: AudioDeviceID) -> MicSilenceCause {
        if transportType(device) == kAudioDeviceTransportTypeBuiltIn, lidClosed() { return .lidClosed }
        if inputMuted(device) { return .muted }
        if let volume = inputVolume(device), volume < 0.001 { return .volumeZero }
        return .unknown
    }

    /// Devices put the input's mute and volume on the main element or on the channels.
    private static let inputElements: [AudioObjectPropertyElement] = [kAudioObjectPropertyElementMain, 1, 2]

    static func inputMuted(_ device: AudioDeviceID) -> Bool {
        inputElements.contains { element in
            var muted = UInt32(0)
            return inputProperty(device, kAudioDevicePropertyMute, element, &muted) && muted != 0
        }
    }

    /// The input volume (0–1; the loudest element), nil if the device has none.
    static func inputVolume(_ device: AudioDeviceID) -> Float32? {
        inputElements.compactMap { element -> Float32? in
            var volume = Float32(0)
            return inputProperty(device, kAudioDevicePropertyVolumeScalar, element, &volume) ? volume : nil
        }.max()
    }

    private static func inputProperty<T: BitwiseCopyable>(_ device: AudioDeviceID, _ selector: AudioObjectPropertySelector,
                                                          _ element: AudioObjectPropertyElement, _ value: inout T) -> Bool {
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioDevicePropertyScopeInput, mElement: element)
        guard AudioObjectHasProperty(device, &address) else { return false }
        var size = UInt32(MemoryLayout<T>.size)
        return AudioObjectGetPropertyData(device, &address, 0, nil, &size, &value) == noErr
    }

    /// IO running on `device` in any process (the menu-bar microphone indicator follows the input's).
    public static func isRunningSomewhere(_ device: AudioDeviceID) -> Bool {
        var running = UInt32(0)
        return HAL.get(device, kAudioDevicePropertyDeviceIsRunningSomewhere, &running) && running != 0
    }

    public static func defaultOutputDevice() -> AudioDeviceID? {
        var device = AudioDeviceID(0)
        guard HAL.get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice, &device),
              device != kAudioObjectUnknown else { return nil }
        return device
    }
}
