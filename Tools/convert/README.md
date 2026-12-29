# Tools/convert

PyTorch → Core ML (`.mlmodelc`) exporters for the models the app ships, plus the PyTorch references and probes they
were checked with. Core ML is the only runtime from app 0.2.5: the Core AI exporters (`.aimodel`, `coreai-torch`,
`coreai-core`, `coreai-opt`) were removed, and the Core AI files already published stay frozen on the server.
`RESULTS*.md`, `results/`, `out/*.log` and the tracked `out/` files are measurement history.

Every exporter is its own uv project in `<model>/coreml/` (Python 3.13, `coremltools`, `torch==2.13.0`) and writes
`<model>/coreml/out/` (gitignored): the compiled `.mlmodelc` (+ its `.mlpackage` source, `sizes.json`) and every
file the app loads next to it, so `out/` is the model directory of the pack. The `.mlmodelc` is compiled with
`xcrun coremlcompiler … --deployment-target 26.0`; the exporters never load a model on the Neural Engine (the ANE
compile happens at the first load in the app or the bench, see `Bench/README.md`). `--check` style parity runs on the
CPU only.

```sh
cd Tools/convert/<model>/coreml
uv sync
uv run export.py --help
```

| Model (pack dir) | Command | `out/` | Files next to the model, written by |
|---|---|---|---|
| GigaAM v3 e2e_rnnt (`ru`: `gigaam_v3_e2e_rnnt/`, `gigaam_v3_e2e_rnnt_fused/`) | `uv run export.py` (`--only aux\|step\|encoder`, `--check-only --audio <wav>`) | `gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc`, `gigaam_v3_e2e_rnnt_step_fp16.mlmodelc`; `fused/` | `frontend.json`, `window.f32`, `mel_filters.f32`, `vocab.json`: `rnnt_common.write_aux`; `fused/rnnt_step_weights.f16/.json`, `fused/vocab_scores.json`: `export_rnnt_weights.py` (also standalone) |
| Parakeet Unified EN v3 (`en`: `parakeet_unified_en/`) | `uv run export.py` (`--only aux\|step\|encoder`) | `parakeet_unified_en_ane_pal6.mlmodelc`, `parakeet_unified_en_step_fp16.mlmodelc` | `mel_filters.f32`, `window.f32`, `vocab.json`, `frontend.json`: `model_fns.write_aux` |
| Nemotron 3 Diarization (not shipped: `nemotron_diar/`) | `uv run export.py` (`--config low`, `--only aux`) | `nemotron_diar_very_low_pal6.mlmodelc` | `window.f32`, `mel_filters.f32`, `pre_encode.f32`, `silence.f32`: `nd_model.front_end_constants` |
| TinyASR (`tiny-*`: `tinyasr/`) | `zsh tinyasr/fetch.sh` (downloads, no export) | `../out/*.tzf` | `silero_vad.onnx`: same script |
| Silero VAD v6 (`core`: `silero_vad/`) | `uv run export.py` (parity vs `silero_vad.jit`) | `silero_vad_v6_fp32_explicit.mlmodelc` | none |
| Smart Turn v3.2 (`core`: `smart_turn/`) | `uv run export.py` (CPU parity vs ONNX fp32) | `smart_turn_v3_2_fp16.mlmodelc` | `mel_filters.f32`: `export.py` (`WhisperFeatureExtractor`, = `smart_turn/reference.py`) |

The aux files are also tracked in git (`gigaam/out/e2e_rnnt/`, `gigaam/out/e2e_rnnt_fused/`,
`parakeet/out/parakeet_unified_en/`, `smart_turn/out/mel_filters.f32`); the exporters reproduce them byte for byte.
The GigaAM encoder and the Parakeet / Nemotron models are 6-bit palettized after conversion with the same settings and
k-means as the shipped (formerly Core AI) assets; `kmeans_memo.py` caches the clustering in `out/kmeans_memo.pkl`
(first GigaAM run 11–25 min, Parakeet ~45 min, Nemotron ~4 min; then seconds).

## Inputs and worktrees

Checkpoints are downloaded on first use. From a worktree, point the exporters at the main checkout's caches:

| Model | Variable | Default |
|---|---|---|
| GigaAM | `GIGAAM_CACHE` (HF cache) | `Tools/convert/.cache` |
| Parakeet | `PARAKEET_CACHE` | `parakeet/.cache` |
| Smart Turn | `SMART_TURN_OUT` (`weights_fp32.npz`, `reference.npz`, tracked) | `smart_turn/out` |
| Nemotron | none: `nemotron_diar/common.py` reads the unpacked `.nemo` from the main checkout's `nemotron_diar/out/` | |

## Shared code

* `gigaam/common.py` (front-end constants, numpy log-mel), `gigaam/rnnt_common.py` (checkpoint loading, pad-masked
  encoder, decoder/joint step, `LinearConv`, vocab, aux writer), `gigaam/export_rnnt_weights.py`.
* `parakeet/common.py` (specs, loading, numpy front end, `stream_windows`, greedy decoding), `parakeet/fastconformer.py`
  (the FastConformer with the ANE fixes), `parakeet/model_fns.py` (the exported functions' modules, aux writer).
* `nemotron_diar/nd_model.py` (`Step`, `StepANE`, `front_end_constants`), `nemotron_diar/stream.py` (numpy blueprint
  of the Swift `NemotronDiarizer`), `nemotron_diar/common.py` (configs, manifests).
* `silero_vad/common.py`, `smart_turn/common.py` + `smart_turn/model.py`.

## References, parity and probes

* `<model>/coreml_probe/`: the probes the exporters were promoted from (own uv projects, `RESULTS.md`). Parity is
  Core ML vs the PyTorch fp32 reference: `gigaam/coreml_probe/encode.py torch`, `step_parity.py torch`,
  `decode.py`; `parakeet/coreml_probe/asr.py torch`; `nemotron_diar/coreml_probe/stream_parity.py` vs `torch_ref.py`;
  `smart_turn/coreml_probe/parity.py` vs the ONNX fp32 reference; `silero_vad/coreml_probe/parity.py` vs
  `silero_vad.jit`. Wrap a first Neural Engine load in `watchdog.py` and run one at a time.
* Nemotron went from the app and the `core` pack with calls (0.2.16); its exporter stays for a possible return.
* PyTorch references against the original frameworks: `parakeet/ref_check.py`, `parakeet/nemo_ref.py`,
  `nemotron_diar/nemo_ref.py` + `check_torch.py` (NeMo env, `nemotron_diar/.venv`), `smart_turn/reference.py`
  (onnxruntime env). `parakeet/` keeps its own uv project for `ref_check.py` / `ane_compare.py`.
* Bench helpers: `nemotron_diar/run_ref.sh`, `postproc.py`, `tune_postproc.py`, `der.py`;
  `smart_turn/run_eval.sh` (perf-dictation sweep on the installed models), `analyze.py`, `make_eval_sets.py`,
  `qualitative.py` (`uv run --project coreml …` from `smart_turn/`).

## History only

`diarization/` (pyannote community-1, LS-EEND), `whisper/`, `qwen/`: `RESULTS.md` only (the Core AI exporters and
their uv projects were removed). `textmodel/` (text model bake-off, PyTorch on MPS) has its own uv project; the
cleanup task list it uses (`tasks.py`) moved there from `qwen/`.
