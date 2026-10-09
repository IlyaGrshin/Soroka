# Nemotron 3 Diarization → Core AI: results

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

NVIDIA **Nemotron 3 Diarization** (streaming Sortformer, 31-layer RoPE Transformer, 99.3 M params, up to 8 speakers
ordered by first arrival, 10 ms output) converted to Core AI and wrapped as `NemotronDiarizer` (Swift,
`SorokaInference/Diarization`). M4, macOS 27.0, coreai-torch 0.4.3 / coreai-opt 0.3.0. Other agents were loading the
machine during most runs (load average 7–11): timings are given idle and under load.

## 1. Source and licence

* HF `nvidia/Nemotron-3-Diarization` (created 2026-09-01, updated 2026-09-24, release 2026-09-23), **not gated**,
  downloaded without login. Licence **OpenMDW-1.1** (commercial use allowed). Card: "ready for commercial or
  non-commercial use", not a preview checkpoint.
* Downloaded: `Nemotron-3-Diarization.nemo` 198.7 MB (sha256 `867c53f5…e96d`, bf16 weights) + README/config/eval
  cards (~70 KB). Not downloaded: `model.safetensors` (397 MB fp32, HF Transformers copy), `q8_0.gguf` (107 MB).
* Fallback (`diar_streaming_sortformer_4spk-v2.1`) not needed.
* The architecture is **not FastConformer**: feature stacking (8 × 128 mel → linear 1024→512) + 31 pre-norm
  Transformer blocks with RoPE (512, 8 heads, FF 2048, GELU) + 512→192 projection + sub-pixel Conv1d upsampler
  (80 → 10 ms) + 2-layer head (8 sigmoids). Streaming = Arrival-Order Speaker Cache (264 frames) + FIFO, re-encoded
  every chunk together with the chunk (no KV cache: the whole [cache | FIFO | chunk | right context] goes through
  the encoder each step).
* NeMo reference: PyPI `nemo-toolkit 3.0.0` has no RoPE encoder → NeMo `main` @ `1688cc3d` (+ lhotse 2.0.0a6),
  env `Tools/convert/nemotron_diar/.venv` (Python 3.12, torch 2.14, CPU).

## 2. Pipeline and assets (`out/coreai/`, main checkout, gitignored)

| file | size | what |
|---|---|---|
| `nemotron_diar_low_fp16.aimodel` | 190 MB | step, static N = 264 + 264 + 9 + 4 = 541 (1.04 s config), `embeds` [1,541,512] f16 + `mask` [1,541] → `probs` [1,4328,8] |
| `nemotron_diar_low_pal6.aimodel` | **79 MB** | same, 6-bit LUT (post-conversion `palettize_weights`, per-grouped-channel, group 16); 4 FF2 matrices with NaN centroids kept fp16; RoPE tables, proj, head fp16 |
| `nemotron_diar_offline_fp16.aimodel` | 190 MB | step for the 30.4 s config, N = 264 + 40 + 340 + 40 = 684 |
| `window.f32`, `mel_filters.f32`, `pre_encode.f32`, `silence.f32`, `model.json` | 2.2 MB | bf16-rounded Hann(400), mel [128,257], stacking projection [512,1024], learnable silence embedding |

Swift does the non-NN parts: NeMo log-mel (pre-emphasis 0.97, center zero pad, log(x + 2⁻²⁴), no normalization),
8-frame stacking projection (vDSP), chunking, FIFO pops and the score-based speaker-cache compression (top-k with a
deterministic tie rule), probability pooling. The step graph sees a **valid prefix + padding** layout: RoPE positions
0..N−1 equal NeMo's, padded keys are masked, padded frames are zeroed before the ±1-frame upsampler conv → exact on
the valid frames.

**ANE layout matters (×13):** the straightforward [1, N, C] export ran at 294 ms/step on "ANE" (Core AI debug info:
≈ 200 ops stayed on GPU, ANE↔GPU hops every layer). Re-authored in the ml-ane-transformers style (`nd_model.StepANE`:
[1, C, 1, S], linears as 1×1 conv, per-head einsum attention with keys on axis 1, rotate-half as a grouped 1×1
conv, channel LayerNorm by hand): 21.8 ms/step, every op ANE-resident; CPU also 616 → 63 ms. `placement.py` prints
residency from `SpecializationOptions.with_debug`.

## 3. Parity

| comparison | max \|Δp\| | mean \|Δp\| | binary agreement (p > 0.5) | DER |
|---|---|---|---|---|
| numpy log-mel vs NeMo preprocessor | 7.6e-5 (log-mel) | 5e-7 | | |
| `stream.py` + torch fp32 step vs NeMo, offline config, ru_mf_1 | 2e-9 | | 100 % | |
| same, 1.04 s config, ru_3spk 90 s | 0.019 | 1.6e-5 | 100 % | |
| Swift + Core AI fp16 ANE vs NeMo, offline config, 26 files | 0.34 | ~2e-4 | ≥ 99.76 % (worst file) | equal ±0.1 (table §4) |
| Swift + Core AI fp16 ANE vs NeMo, 1.04 s config, RU 6 files | 0.24 | 2.5e-4 | ≥ 99.95 % | 16.0 vs 16.0 |
| Swift + Core AI pal6 ANE vs NeMo, 1.04 s, RU | 0.20 | | ≥ 99.97 % | 16.0 vs 16.0 |
| Swift + Core AI fp16 CPU vs NeMo, 1.04 s, RU | 0.23 | | ≥ 99.99 % | |

## 4. DER

Sets (bench agent's manifests, read only): AMI 4 test meetings (Mix-Headset, 1.8 h), RU 6 synthetic 2–3-speaker
dialogues from Russian LibriSpeech (25 min), YT-RU 16 five-minute excerpts of Russian YouTube podcasts (80 min).
"raw" = NeMo default post-processing (threshold 0.5, no smoothing); "b0.5" = same-speaker gaps < 0.5 s bridged.
LS-EEND / pyannote numbers are the bench agent's runs scored with the same scorer.

Bench references, collar 0.25, overlap scored (`score.sh` / `der.py`):

| system | AMI | RU | YT-RU |
|---|---|---|---|
| NeMo fp32, offline 30.4 s, raw / b0.5 | 28.6 / 23.7 | 16.0 / 10.7 | 16.0 / 13.7 |
| NeMo fp32, 1.04 s, raw / b0.5 | (ES2004a only, §5) | 16.0 / 10.8 | (3 files, §5) |
| **Core AI fp16 ANE, 1.04 s (Swift)**, raw / b0.5 | 28.9 / 23.9 | 16.0 / 10.8 | 15.8 / **13.4** |
| Core AI pal6 ANE, 1.04 s (Swift), raw / b0.5 | 29.1 / 24.0 | 16.0 / 10.9 | 15.6 / **13.1** |
| Core AI fp16 ANE, offline (Swift), raw / b0.5 | 28.6 / 23.7 | 16.0 / 10.7 | 16.1 / 13.8 |
| LS-EEND `ami` (live default) | 23.2 | **4.3** | 30.8 |
| LS-EEND `dih3` | 48.4 | 18.2 | 30.6 |
| pyannote community-1 (post-call) | **16.1** | 18.9 | 16.2 |

AMI with the **forced-alignment references the model card uses** (nttcslab-sp/diar-forced-alignment, collar 0):

| system | AMI (4 files) |
|---|---|
| NeMo offline | 13.2 (card, full MHM test: 9.25) |
| Core AI fp16 ANE 1.04 s / offline | **13.6** / 13.2 |
| Core AI pal6 ANE 1.04 s | 13.8 |
| LS-EEND `ami` | 42.7 |
| pyannote community-1 | 38.3 |

Reading: speaker **confusion** is where Nemotron wins everywhere (AMI 1.4 vs 4.1 LS-EEND / 3.7 pyannote; RU 0.1;
YT-RU 2.4 vs 15.8 LS-EEND / 4.6 pyannote). Its DER on the bench references is dominated by **miss**: it predicts
word-tight speech, while the bench AMI (pyannote `only_words`) and especially the RU references (one segment per
utterance including pauses) mark pauses as speech. With the tight forced-alignment references the picture inverts
(13.6 vs 42.7 / 38.3). For live caption speaker labels (who is talking, not exact boundaries) confusion and change
detection are what matters; YT-RU (real Russian conversations) is the closest proxy: 13.4 vs 30.8 for LS-EEND.

**0.64 s and 0.32 s configs (2026-10-07, YT-RU only, pal6 ANE, b0.5):** `very_low` (N = 264 + 264 + 6 + 2 = 536)
DER 13.0 (confusion 1.9), label latency 0.66 s, step 18.9 ms P50 / 21.7 P95 per 0.48 s; `ultra_low` (N = 532) DER 13.4,
0.34 s, ≈ 19 ms per 0.24 s. Post-call (app mode) with `very_low`: DER 10.7, 42 ms per audio second. `very_low_pal6`
is the shipped asset since then (`Bench/results/nemotron_very_low_1007`, plan.md «Nemotron: живые метки 0.64 с»).

## 5. Latency per step (one chunk = 0.72 s of audio at the 1.04 s config)

| asset | ANE idle | ANE under load | CPU idle | CPU under load |
|---|---|---|---|---|
| fp16, N = 541 (Swift / Python probe) | **19.6** / 19.5 ms (p95 24) | 31–44 ms | 61 ms | 280–350 ms |
| pal6, N = 541 (Swift / Python probe) | 21.7 / 19.8 ms (p95 29) | 41–43 ms | | |
| fp16 offline, N = 684 (one step per 27.2 s) | 27.9 ms | | | |
| fp16 [1,N,C] layout (not used) | 294 ms | | 616 ms | |

"Idle" = load average ≈ 4 (other agents still running), "under load" = 7–11. Whole Swift pipeline (front-end +
steps + bookkeeping) RTFx 35 (fp16) / 31 (pal6) idle, 16–22 under load; the NN step is ~2.7 % of real time on the
ANE. First ANE specialization 22–37 s (cached afterwards). pal6 is not faster on the ANE for this model (unlike
GigaAM), just 2.4× smaller with the same DER. End-to-end label latency = 1.04 s input buffer + one step (~20 ms).

NeMo fp32 at the 1.04 s config on subsets (CPU, RTFx 0.6–1.4, too slow for all sets) vs the Swift/Core AI run on the
same files: AMI ES2004a 25.6 / 25.6 (pal6 25.6), FA references collar 0: 9.7 / 9.7; YT-RU 3 files 16.5 / 16.6
(pal6 16.6); binary agreement ≥ 99.9 %.

## 6. Integration (not wired: CallController/CaptionsPanel belong to another agent)

Install `out/coreai/{nemotron_diar_low_pal6.aimodel, *.f32}` as `<models>/nemotron_diar/`, then in place of the
LS-EEND block of `CallController` (both the call and the captions-only paths):

```swift
// ModelLocator
static func nemotronDiarization() -> URL? {
    let dir = modelsDirectory.appending(path: "nemotron_diar")
    return FileManager.default.fileExists(atPath: dir.appending(path: "nemotron_diar_low_pal6.aimodel").path) ? dir : nil
}
// CallController — live speaker labels (1.04 s + ~20 ms ANE per 0.72 s step), LS-EEND as fallback
if let dir = ModelLocator.nemotronDiarization() {
    let stream = try await NemotronDiarizer(directory: dir, file: "nemotron_diar_low_pal6.aimodel")
        .makeStream(retainActivity: false)
    diarizationTask = Task {
        for await chunk in streams[1] {
            guard let frames = try? await stream.feed(chunk.samples), !frames.isEmpty,
                  let speaker = NemotronDiarizer.dominantSpeaker(frames) else { continue }
            await MainActor.run { panel.setSpeaker(speaker) }
        }
    }
} else if let ls = ModelLocator.lsEEND() { /* existing LS-EEND code */ }
```

Speaker slots are arrival-ordered (0 = first voice heard) and stable for the whole session (speaker cache), up to 8.
Post-call: `NemotronDiarizer(directory:file: "nemotron_diar_offline_fp16.aimodel").diarize(audio, bridge: 0.5)`
returns `[SpeakerTurn]` like `PyannoteDiarizer` (whole call ≈ 1000× real time on the ANE).

## 7. Reproduce

```sh
cd Tools/convert/nemotron_diar
.venv/bin/python nemo_ref.py --set ru --config low          # NeMo reference (CPU, slow for streaming configs)
.venv/bin/python check_torch.py --set ru --id ru_mf_1 --config offline   # numpy/torch blueprint == NeMo
../.venv/bin/python export.py --config low --variant fp16   # also: --variant pal6, --config offline
../.venv/bin/python parity.py --asset out/coreai/nemotron_diar_low_fp16.aimodel --unit ane --probe
zsh run_swift.sh nemotron_diar_low_fp16.aimodel ane ru ami ytru   # soroka-bench diarize --engine nemotron …
.venv/bin/python postproc.py out/swift/<run>/<set> --set <set> --bridge 0.5
.venv/bin/python der.py --set ami [--collar 0 --ref-dir out/fa_rttm] <runs…>;  zsh score.sh <set> <runs…>
```

## 8. Post-processing tuning (2026-10-07, very_low_pal6, YT-RU; `plan.md` «Постобработка Nemotron»)

`postproc.py` now has NeMo-style hysteresis (`--onset/--offset`), `--pad-onset/--pad-offset`, `--min-on`, the bridge
(= min_duration_off), the post-call app mode (`--exclusive`) and a replay of the live smoother (`--live`, matches the
Swift `NemotronLabeller` on 99.97 % of frames). `tune_postproc.py <probs run> --mode exclusive|overlap|live
[--grid bridge] [--constrain]` grid-searches with leave-one-video-out folds (fast frame DER, = pyannote ±0.1).

- Post-call (`--normalize --exclusive`): only the bridge matters. 0.5 → 1.0 s: DER 10.7 → 10.1 (miss 4.6 → 2.9,
  FA 2.4 → 3.4, confusion 3.8 = 3.8, flips unchanged); held-out 10.2. Hysteresis/pads/min-on add ≤ 0.1 and raise
  confusion. Shipped as the `speakers.offline` route parameter `bridge 1.0`.
- Live labels as shown (`soroka-bench live-diarize --labeller nemotron`): DER 12.3 (miss 8.1 / FA 1.8 / conf 2.4),
  change F1 0.76, 5.0 flips/min, label P50 0.74 s. Causal fills cut DER to ≈ 9.2–9.4 but always raise confusion
  (+0.1–0.4); not adopted. The old 13.0 "live" figure was offline turns with a 0.5 s bridge (needs future frames).
