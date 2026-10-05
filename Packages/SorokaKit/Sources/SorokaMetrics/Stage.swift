/// Named boundaries on the critical paths. Names are stable: they are used as
/// signpost names, JSON keys in bench results and baselines in the perf gate.
public enum Stage: String, Sendable, Codable, CaseIterable, Hashable {
    // Dictation
    case hotkeyDown = "dictation.hotkey_down"
    case hotkeyCallback = "dictation.hotkey_callback"
    case firstAudioBuffer = "dictation.first_audio_buffer"
    case hotkeyUp = "dictation.hotkey_up"
    case lastAudioBuffer = "dictation.last_audio_buffer"
    case asrTailDone = "dictation.asr_tail_done"
    case postProcessed = "dictation.post_processed"
    case inserted = "dictation.inserted"
    case textVisible = "dictation.text_visible"

    // Live captions
    case chunkReceived = "live.chunk_received"
    case chunkDecoded = "live.chunk_decoded"
    case captionShown = "live.caption_shown"

    // Model lifecycle
    case modelLoadStart = "model.load_start"
    case modelLoaded = "model.loaded"
    case modelWarm = "model.warm"
}

/// Interval metrics derived from stage pairs. Each one has a budget in `PerfBudgets`.
public enum Metric: String, Sendable, Codable, CaseIterable, Hashable {
    case hotkeyLatency = "dictation.hotkey_latency_ms"
    case firstBufferLatency = "dictation.first_buffer_ms"
    case captureTail = "dictation.capture_tail_ms"
    case asrTail = "dictation.asr_tail_ms"
    case postProcess = "dictation.post_ms"
    case insert = "dictation.insert_ms"
    case endToEnd = "dictation.e2e_ms"
    case endToEndVisible = "dictation.e2e_visible_ms"

    case asrSegment = "asr.segment_ms"
    case asrRTFx = "asr.rtfx"

    case liveChunkCompute = "live.chunk_compute_ms"
    case livePartialLatency = "live.partial_latency_ms"

    case modelLoad = "model.load_ms"
    case modelWarmup = "model.warmup_ms"

    /// Stage pair the metric is measured between, when it is a plain interval.
    public var interval: (from: Stage, to: Stage)? {
        switch self {
        case .hotkeyLatency: (.hotkeyDown, .hotkeyCallback)
        case .firstBufferLatency: (.hotkeyCallback, .firstAudioBuffer)
        case .captureTail: (.hotkeyUp, .lastAudioBuffer)
        case .asrTail: (.hotkeyUp, .asrTailDone)
        case .postProcess: (.asrTailDone, .postProcessed)
        case .insert: (.postProcessed, .inserted)
        case .endToEnd: (.hotkeyUp, .inserted)
        case .endToEndVisible: (.hotkeyUp, .textVisible)
        case .liveChunkCompute: (.chunkReceived, .chunkDecoded)
        case .modelLoad: (.modelLoadStart, .modelLoaded)
        case .modelWarmup: (.modelLoaded, .modelWarm)
        case .asrSegment, .asrRTFx, .livePartialLatency: nil
        }
    }
}
