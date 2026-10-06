import Foundation

/// Finds installed model packs. Release: ~/Library/Application Support/Soroka/models/<engine>/.
/// Development: `SOROKA_MODELS` env var (e.g. Tools/convert/gigaam/out).
///
/// Shipping set (stage-2 cleanup, 2026-10-06): GigaAM v3 e2e_rnnt pal6 (+ Swift decoder weights), Parakeet Unified EN
/// (split assets), Nemotron 3 Diarization (live low_pal6 / post-call offline_fp16), Silero VAD, Smart Turn.
/// GigaAM ctc, Parakeet Ultra, pyannote, LS-EEND and Whisper are bench-only (`SorokaReference`, Bench/README.md).
enum ModelLocator {
    static var modelsDirectory: URL {
        if let override = ProcessInfo.processInfo.environment["SOROKA_MODELS"] {
            return URL(filePath: override)
        }
        return URL.applicationSupportDirectory.appending(path: "Soroka/models")
    }

    /// Removed from the app (GigaAM ctc, Parakeet Ultra are no longer shipped or routed): always nil. Kept only so
    /// `AppModel.makeEngine`'s old explicit-engine branches compile until they are dropped there.
    static func gigaAM() -> (url: URL, quantization: String)? { nil }
    static func parakeetUltra() -> (url: URL, quantization: String)? { nil }

    /// Silero VAD (explicit-state fp32, CPU), if installed; the energy VAD is the fallback.
    static func sileroVAD() -> URL? {
        for dir in [modelsDirectory.appending(path: "silero_vad"), modelsDirectory] {
            let url = dir.appending(path: "silero_vad_v6_fp32_explicit.aimodel")
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    /// Smart Turn v3.2 end-of-utterance detector (fp16, ANE) with its `mel_filters.f32`, if installed.
    static func smartTurn() -> URL? {
        for dir in [modelsDirectory.appending(path: "smart_turn"), modelsDirectory] {
            let url = dir.appending(path: "smart_turn_v3_2_fp16.aimodel")
            if FileManager.default.fileExists(atPath: url.path),
               FileManager.default.fileExists(atPath: dir.appending(path: "mel_filters.f32").path) { return url }
        }
        return nil
    }

    /// Parakeet Unified EN (English dictation, captions, calls). The shared ANE asset first (`parakeet_unified_en_v3`:
    /// offline buckets + streaming window, one weight set), then the split assets (`parakeet_unified_en_v2`: the
    /// 560 ms streaming window on the ANE, 6-bit LUT, 0.2 s load + the fp16 decoder/joint for the CPU + the offline
    /// sibling — `ParakeetEngine.Assets`); the URL is the streaming asset (what captions load and the app prewarms).
    /// Fallback: the legacy single `pal6` asset (544 MB, runs on the GPU, ~25 s load on every launch).
    static func parakeetUnified() -> (url: URL, quantization: String)? {
        for dir in [modelsDirectory.appending(path: "parakeet_unified_en"), modelsDirectory] {
            for file in ["parakeet_unified_en_ane_pal6", "parakeet_unified_en_stream_pal6", "parakeet_unified_en_pal6"] {
                let url = dir.appending(path: "\(file).aimodel")
                if FileManager.default.fileExists(atPath: url.path) { return (url, "pal6") }
            }
        }
        return nil
    }

    /// GigaAM-v3 e2e_rnnt directory (ANE encoder buckets + 3 MB decoder/joint asset) — RU dictation, captions, calls.
    static func gigaAMRNNT() -> URL? {
        let dir = modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt")
        return FileManager.default.fileExists(atPath: dir.appending(path: "gigaam_v3_e2e_rnnt_fp16_ane.aimodel").path) ? dir : nil
    }

    /// Swift RNN-T decoder weights + piece scores for GigaAM e2e_rnnt (`rnnt_step_weights.f16`, `vocab_scores.json`).
    static var gigaAMRNNTFused: URL { modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused") }

    /// Nemotron 3 Diarization streaming step (6-bit, ANE) — live speaker labels.
    static func nemotronDiarization() -> URL? {
        let dir = modelsDirectory.appending(path: "nemotron_diar")
        return FileManager.default.fileExists(atPath: dir.appending(path: "nemotron_diar_low_pal6.aimodel").path) ? dir : nil
    }

    /// Nemotron 3 Diarization offline step (30 s chunks, fp16, ANE) — post-call speaker turns.
    static let nemotronOfflineFile = "nemotron_diar_offline_fp16.aimodel"
    static func nemotronOfflineDiarization() -> URL? {
        let dir = modelsDirectory.appending(path: "nemotron_diar")
        return FileManager.default.fileExists(atPath: dir.appending(path: nemotronOfflineFile).path) ? dir : nil
    }
}
