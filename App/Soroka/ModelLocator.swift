import Foundation
import SorokaDelivery
import SorokaInference

/// Finds installed models. Downloaded packs live in ~/Library/Application Support/Soroka/models/<pack>/<path>
/// (`ModelDownloader`, packs from `packs.json`); development symlinks (`Tools/install_dev_models.sh`) at
/// models/<path> take precedence. `SOROKA_MODELS` overrides the directory (e.g. Tools/convert/gigaam/out).
///
/// Shipping set (stage-2 cleanup, 2026-10-06): GigaAM v3 e2e_rnnt pal6 (+ Swift decoder weights), Parakeet Unified EN
/// (split assets), Nemotron 3 Diarization (very_low_pal6, 0.64 s, for live and post-call), Silero VAD, Smart Turn.
/// GigaAM ctc, Parakeet Ultra, pyannote, LS-EEND and Whisper are bench-only (`SorokaReference`, Bench/README.md).
enum ModelLocator {
    static var modelsDirectory: URL {
        if let override = ProcessInfo.processInfo.environment["SOROKA_MODELS"] {
            return URL(filePath: override)
        }
        return URL.applicationSupportDirectory.appending(path: "Soroka/models")
    }

    /// The bundled pack list (ids, titles, languages).
    static let catalog: PackCatalog = (try? PackCatalog.bundled()) ?? PackCatalog(packs: [])

    /// Pack directories searched after the direct path.
    static var packIDs: [String] { catalog.packs.map(\.id) }

    /// `relative` (a path of the models layout, as in `routing.json`) if installed, directly or inside a pack. On the
    /// Core ML runtime (the default everywhere) a Core AI asset path `<name>.aimodel`
    /// resolves to its `<name>.mlmodelc` sibling, or to itself while it is alone there on macOS 27 (a pack installed
    /// by an older app, until its Core ML variant replaces it; `ModelRuntime.candidates`).
    static func resolve(_ relative: String) -> URL? {
        ModelRuntime.candidates(relative).lazy.compactMap { ModelLayout.resolve($0, root: modelsDirectory, packIDs: packIDs) }.first
    }

    /// Removed from the app (GigaAM ctc, Parakeet Ultra are no longer shipped or routed): always nil. Kept only so
    /// `AppModel.makeEngine`'s old explicit-engine branches compile until they are dropped there.
    static func gigaAM() -> (url: URL, quantization: String)? { nil }
    static func parakeetUltra() -> (url: URL, quantization: String)? { nil }

    /// Silero VAD (explicit-state fp32, CPU), if installed; the energy VAD is the fallback.
    static func sileroVAD() -> URL? {
        resolve("silero_vad/silero_vad_v6_fp32_explicit.aimodel") ?? resolve("silero_vad_v6_fp32_explicit.aimodel")
    }

    /// Smart Turn v3.2 end-of-utterance detector (fp16, ANE) with its `mel_filters.f32`, if installed.
    static func smartTurn() -> URL? {
        for file in ["smart_turn/smart_turn_v3_2_fp16.aimodel", "smart_turn_v3_2_fp16.aimodel"] {
            if let url = resolve(file),
               FileManager.default.fileExists(atPath: url.deletingLastPathComponent().appending(path: "mel_filters.f32").path) {
                return url
            }
        }
        return nil
    }

    /// Parakeet Unified EN (English dictation, captions, calls). The shared ANE asset first (`parakeet_unified_en_v3`:
    /// offline buckets + streaming window, one weight set), then the split assets (`parakeet_unified_en_v2`: the
    /// 560 ms streaming window on the ANE, 6-bit LUT, 0.2 s load + the fp16 decoder/joint for the CPU + the offline
    /// sibling — `ParakeetEngine.Assets`); the URL is the streaming asset (what captions load and the app prewarms).
    /// Fallback: the legacy single `pal6` asset (544 MB, runs on the GPU, ~25 s load on every launch).
    static func parakeetUnified() -> (url: URL, quantization: String)? {
        for file in ["parakeet_unified_en_ane_pal6", "parakeet_unified_en_stream_pal6", "parakeet_unified_en_pal6"] {
            if let url = resolve("parakeet_unified_en/\(file).aimodel") ?? resolve("\(file).aimodel") { return (url, "pal6") }
        }
        return nil
    }

    /// GigaAM-v3 e2e_rnnt directory (ANE encoder buckets + 3 MB decoder/joint asset) — RU dictation, captions, calls.
    static func gigaAMRNNT() -> URL? {
        resolve("gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.aimodel")?.deletingLastPathComponent()
    }

    /// Swift RNN-T decoder weights + piece scores for GigaAM e2e_rnnt (`rnnt_step_weights.f16`, `vocab_scores.json`).
    static var gigaAMRNNTFused: URL {
        resolve("gigaam_v3_e2e_rnnt_fused") ?? modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused")
    }

    /// Nemotron 3 Diarization streaming step (6-bit, ANE) — live speaker labels and post-call turns: the 0.64 s asset
    /// (since 2026-10-07), else the 1.04 s one that earlier packs installed.
    static let nemotronStepFiles = ["nemotron_diar_very_low_pal6.aimodel", "nemotron_diar_low_pal6.aimodel"]
    static func nemotronDiarizationStep() -> URL? {
        nemotronStepFiles.lazy.compactMap { resolve("nemotron_diar/\($0)") }.first
    }

    /// Nemotron 3 Diarization offline step (30 s chunks, fp16, ANE) — post-call speaker turns.
    static let nemotronOfflineFile = "nemotron_diar_offline_fp16.aimodel"
    static func nemotronOfflineDiarization() -> URL? {
        resolve("nemotron_diar/\(nemotronOfflineFile)")?.deletingLastPathComponent()
    }

    /// Languages with an installed recognizer (downloaded pack or development models).
    static var installedLanguages: Set<String> {
        var out = Set<String>()
        if gigaAMRNNT() != nil { out.insert("ru") }
        if parakeetUnified() != nil { out.insert("en") }
        return out
    }
}
