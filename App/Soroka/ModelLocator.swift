import Foundation
import SorokaDelivery
import SorokaInference

/// Finds installed models. Downloaded packs live in ~/Library/Application Support/Soroka/models/<pack>/<path>
/// (`ModelDownloader`, packs from `packs.json`); development symlinks (`Tools/install_dev_models.sh`) at
/// models/<path> take precedence. `SOROKA_MODELS` overrides the directory (e.g. Tools/convert/gigaam/out).
///
/// Shipping set (Core ML `.mlmodelc`): GigaAM v3 e2e_rnnt pal6 (+ Swift decoder weights), Parakeet Unified EN (one
/// shared ANE asset + step), Nemotron 3 Diarization (very_low_pal6, 0.64 s, for live and post-call), Silero VAD, Smart
/// Turn. A pack an older app installed for Core AI on macOS 27 holds only `.aimodel` files: nothing here finds them, so
/// its models count as not installed until `RuntimeMigration` swaps in the Core ML variant.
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

    /// `relative` (a path of the models layout, as in `routing.json`) if installed, directly or inside a pack.
    static func resolve(_ relative: String) -> URL? {
        ModelLayout.resolve(relative, root: modelsDirectory, packIDs: packIDs)
    }

    /// Silero VAD (explicit-state fp32, CPU), if installed; the energy VAD is the fallback.
    static func sileroVAD() -> URL? {
        resolve("silero_vad/silero_vad_v6_fp32_explicit.mlmodelc") ?? resolve("silero_vad_v6_fp32_explicit.mlmodelc")
    }

    /// Smart Turn v3.2 end-of-utterance detector (fp16, ANE) with its `mel_filters.f32`, if installed.
    static func smartTurn() -> URL? {
        for file in ["smart_turn/smart_turn_v3_2_fp16.mlmodelc", "smart_turn_v3_2_fp16.mlmodelc"] {
            if let url = resolve(file),
               FileManager.default.fileExists(atPath: url.deletingLastPathComponent().appending(path: "mel_filters.f32").path) {
                return url
            }
        }
        return nil
    }

    /// Parakeet Unified EN (English dictation, captions, calls): the shared ANE asset (offline buckets + 560 ms
    /// streaming window, one 6-bit weight set) with its fp16 decoder/joint for the CPU (`ParakeetEngine.Assets`).
    static func parakeetUnified() -> (url: URL, quantization: String)? {
        let file = "parakeet_unified_en_ane_pal6.mlmodelc"
        return (resolve("parakeet_unified_en/\(file)") ?? resolve(file)).map { ($0, "pal6") }
    }

    /// GigaAM-v3 e2e_rnnt directory (ANE encoder buckets + 3 MB decoder/joint asset) — RU dictation, captions, calls.
    static func gigaAMRNNT() -> URL? {
        resolve("gigaam_v3_e2e_rnnt/gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc")?.deletingLastPathComponent()
    }

    /// Swift RNN-T decoder weights + piece scores for GigaAM e2e_rnnt (`rnnt_step_weights.f16`, `vocab_scores.json`).
    static var gigaAMRNNTFused: URL {
        resolve("gigaam_v3_e2e_rnnt_fused") ?? modelsDirectory.appending(path: "gigaam_v3_e2e_rnnt_fused")
    }

    /// Nemotron 3 Diarization streaming step (6-bit, ANE) — live speaker labels and post-call turns: the 0.64 s asset
    /// (since 2026-10-07), else the 1.04 s one that earlier packs installed.
    static let nemotronStepFiles = ["nemotron_diar_very_low_pal6.mlmodelc", "nemotron_diar_low_pal6.mlmodelc"]
    static func nemotronDiarizationStep() -> URL? {
        nemotronStepFiles.lazy.compactMap { resolve("nemotron_diar/\($0)") }.first
    }

    /// Nemotron 3 Diarization offline step (30 s chunks, fp16, ANE) — post-call speaker turns.
    static let nemotronOfflineFile = "nemotron_diar_offline_fp16.mlmodelc"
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
