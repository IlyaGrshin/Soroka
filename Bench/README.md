# Bench

`soroka-bench` (Swift, `Packages/SorokaKit`) runs the app's own pipelines; Python scripts score and gate.

```sh
# data
uv run scripts/make_tts_set.py                       # TTS smoke set → data/tts, manifests/tts_smoke_{ru,en}.jsonl
# accuracy + throughput
soroka-bench asr --engine gigaam --model <x.aimodel> --compute cpu|ane|gpu --manifest manifests/<m>.jsonl
soroka-bench asr --engine apple --lang en --manifest manifests/tts_smoke_en.jsonl
uv run scripts/score.py results/<run>                # WER/CER (numbers spelled out), punct F1, RTFx
# real-speech test sets (FLEURS ru/en, Golos crowd/farfield, LibriSpeech clean/other)
uv run --with pyarrow scripts/fetch_datasets.py [--only <set> …]
# duels (full matrix) and summary with the "plain" subset (no digits/Latin in any hypothesis)
zsh scripts/run_duel_ru.sh; zsh scripts/run_duel_wave2.sh
uv run scripts/summarize_duel.py results/duel_ru --out results/summary_ru.md
# engines: --engine gigaam|parakeet|whisper|apple  (--model <asset>, --compute ane|cpu|gpu, --lang for apple)
#   shipped: gigaam-rnnt (pal6_v2), parakeet (Unified EN shared ANE asset v3 + step), Nemotron diarization, Silero, Smart Turn;
#   reference only (historical comparisons, not in the app — target SorokaReference): gigaam ctc, Parakeet Ultra,
#   Parakeet Unified fp16/int8, Whisper, pyannote, LS-EEND, embedding labeller (plan.md «Чистка моделей, этап 2»)
# GigaAM rnnt: --engine gigaam-rnnt --model …/e2e_rnnt --step-dir …/e2e_rnnt_fused [--rnnt-decode coreai|hybrid|swift]
#   contextual biasing: --bias manifests/bias_terms_ru.txt [--bias-weight 3 --bias-slack 2 --bias-over-blank 1]
python3 scripts/make_bias_set.py                     # rare-term TTS set → manifests/tts_bias_ru.jsonl
uv run --with jiwer --with num2words scripts/score_bias.py results/<run> …   # term recall + WER
# live captions (buffered streaming, simulated real time): WER of the committed text + latency/flicker/compute per hop
soroka-bench asr-stream --model …/parakeet_unified_en_ane_pal6.aimodel --latency 560ms [--volatile 0|1] --manifest …  # EN
soroka-bench asr-stream --engine gigaam-rnnt --model …/e2e_rnnt_pal6 --step-dir …/e2e_rnnt_fused --hop 0.32 \
                        --vad <silero .aimodel> --manifest …   # RU → live.{partial,first_seen,committed}_ms, live.hop_ms, live.flicker_per_min
# latency
soroka-bench perf-dictation --engine … --manifest … [--no-incremental] [--no-speculative] [--release-delay 250]
                            [--vad energy|<silero explicit .aimodel>] [--speed 50] --warmup 1 --repeat 10
                            [--smart-turn <smart_turn_v3_2_fp16.aimodel> --turn-threshold 0.7 --turn-pause 0.2
                             --incomplete-pause 0.7 --turn-compute ane] [--min-pause 0.35]
                            [--streaming-partials 0|1 --partial-hop 0.32] [--lead-in 0.1 --drop-start-ms 45]
                            # → dictation.speech_end_to_segment_ms, dictation.turn_ms, segments.jsonl, hypotheses.jsonl
                            #   dictation.word_visible_ms: word end (offline gigaam-rnnt pass) → first shown with its final
                            #   spelling (partial or segment); partial_updates_per_s, partial_ms, first_word_ok
                            [--live-insert 0|1 --insert-target ax|pasteboard --live-hold 1 --live-punct-hold 2
                             --live-min-words 1 --live-min-interval 0 --field-prefix "…" --replacements map.txt]
                            #   live insertion into a simulated field: word_inserted_ms, insert_calls_per_item,
                            #   live_chunks/divergences_per_item, live_identical (vs a shadow field with segment-wise insertion)
# microphone cold start (on-demand input): AVAudioEngine start, speech lost before the first captured sample, device idle
soroka-bench mic-start [--backend avengine|avengine-input|auhal|all] [--idle stop|stop-prepared|pause|all] [--cycles 20] [--io 256]
                            #   needs mic permission; also mic.output_running (output device woken), level of a 3 s capture
soroka-bench mic-start --compare avengine,auhal   # same audio through two backends at once: correlation, RMS
                            #   (score with Tools/convert/smart_turn/analyze.py; sets: manifests/turn_*_ru.jsonl)
uv run scripts/perf_gate.py results/<run>/perf.json  # budgets + regression vs baselines/<suite>.json
# calls: quiet speakers through the live path (CallTranscriber: Silero → ASR) and the post-call pass (pyannote → per turn)
uv run --with numpy --with soundfile scripts/make_quiet_set.py manifests/fleurs_ru_test_100.jsonl --db -30   # → *_q30
soroka-bench call-vad --manifest … --engine gigaam --model … --vad <silero> [--diarize <pyannote dir>] [--normalize 0]
                      # utterances joined into 10-utterance calls → hypotheses.jsonl (live), final/hypotheses.jsonl
soroka-bench call-vad --noise-only true --engine … --vad … [--diarize …]   # false speech on silence/noise
# live speaker labels for captions (simulated real time, 100 ms tap chunks): DER (collar 0.25), change P/R/F1,
# flips/min, label latency, compute per audio second. Sets: manifests/diar_{ytru,ru,ami}.jsonl
python3 scripts/make_ytru_set.py      # real RU YouTube talks (leshinsky/ru-youtube-diarization, Apache-2.0) → 16 × 5 min
uv run --with pyarrow --with soundfile --with numpy --with librosa scripts/make_ru_dialogs.py   # RuLS dialogs mf/mm/ff/3spk
zsh scripts/run_live_diar.sh ytru <run> --labeller embedding --pyannote-dir @PYANNOTE@ [--compute ane] [--segmenter vad --vad @SILERO@]
zsh scripts/run_live_diar.sh ytru <run> --labeller lseend --lseend-dir @LSEEND@ [--min-turn 0.5]   # --min-turn 0 = old raw argmax
zsh scripts/score_live_diar.sh ytru <run> [<run> …] [-v]
# calls list load (metadata from the index vs decoding every transcript)
soroka-bench calls-list [--calls 1000] [--segments 300]
# call detection as the app does it (Core Audio listeners) or the old 3 s poll: prints each change, scans, event → detected
soroka-bench call-watch [--mode events|poll] [--seconds 600]   # idle wake-ups: top -l 1 -stats pid,command,idlew -pid <pid>
# model load path as the app does it: aot / aotCache / cache / jit + ms (fresh binary name = empty cache namespace)
soroka-bench runner-load --model <x.aimodel> --compute ane|cpu [--only f1,f2] [--prewarm 1] [--cpu-bridge 0]
                        [--features <raw f16 input> --length <n> --dump <raw f32 output>]   # compare with Python
zsh ../Tools/aot_compile.sh [h16g …]                  # <name>.<arch>.aimodelc next to the shipped ANE assets
# Runtime: Core ML by default on every OS, as the app (since 2026-10-09; plan.md «Core ML везде»): every suite loads
# <name>.mlmodelc next to <name>.aimodel, an asset with only its .aimodel loads on Core AI (the app's migration fallback).
# SOROKA_RUNTIME=coreai forces Core AI (macOS 27; METRICS rows measured before 2026-10-09 without SOROKA_RUNTIME are
# Core AI), SOROKA_RUNTIME=coreml is strict Core ML (a missing .mlmodelc = model not found).
# Reference models (Whisper, pyannote, LS-EEND), `leak` and `runtime-parity` need macOS 27.
soroka-bench asr --engine gigaam-rnnt --model <dir with both> --step-dir … --manifest …      # Core ML
SOROKA_RUNTIME=coreai soroka-bench asr --engine gigaam-rnnt --model <dir with both> --step-dir … --manifest …   # Core AI
soroka-bench runtime-parity --model <dir with both> --step-dir … --manifest manifests/fleurs_ru_test_100.jsonl \
                            [--calls 50 --gap-ms 0 --priority utility --transcribe 0]   # Core ML vs Core AI in one process
soroka-bench runtime-parity --kind vad --model <silero_vad_v6_fp32_explicit.aimodel> --manifest a.jsonl,b.jsonl [--limit 20]
soroka-bench runtime-parity --kind turn --model <smart_turn_v3_2_fp16.aimodel> --manifest manifests/turn_fleurs_ru.jsonl,… [--step 0.5]
# Nemotron / Parakeet: the usual suites twice, SOROKA_RUNTIME=coreai and =coreml (diarize/live-diarize → score.sh; asr/asr-stream → score.py)
soroka-bench runner-load --model <x.mlmodelc> --compute ane [--per-function 0 --cpu-bridge 2000]   # compile per function, bridge
                        [--calls 40 --gap-ms 300 --priority utility]   # + warm latency of every function (idle gap = dictation/captions pattern)
# Core ML specialization (CoreMLSpecialization.policy): default on the ANE, fast on CPU-only loads (plan.md «Core ML везде»);
# SOROKA_COREML_SPECIALIZATION=fast|default applies one to every load (A/B); a fresh binary name per cold run
soroka-bench step-profile --model <…_step_fp16.mlmodelc> [--aimodel <…_step_fp16.aimodel>] [--burst 30 --idle 20]
                          [--functions decoder,joint] [--stateful 1]   # where an RNN-T decoder step's time goes (Core ML vs Core AI)
soroka-bench step-profile --model <…_step_fp16.mlmodelc> --aimodel <…_step_fp16.aimodel> --ab 1 [--layers 2 --hidden 640]
                          [--rounds 4 --burst 30 --idle 20]   # decoder + joint on both runtimes in one process, blocks A B B A
soroka-bench runtime-parity --kind diar --dir <nemotron_diar> --manifest manifests/diar_ytru.jsonl [--limit 4 --seconds 120]
                            [--chunk-ms 100 --gap-ms 100]   # Nemotron step on both runtimes per file + frame agreement
#   --kind encoder [--functions encoder_stream_560ms --gap-ms 560]; --kind turn prints model vs front end per runtime
#   one-session A/B of all models: plan.md «Core AI против Core ML: сравнение в одной сессии»
# language ID (RU/EN) from the recognizers' confidence: features + cascade decision on 0.5/1/2/3 s of speech
python3 scripts/make_codeswitch_set.py               # RU sentences with English terms (Milena) → manifests/tts_codeswitch_ru.jsonl
soroka-bench lid --ru-model <gigaam e2e_rnnt> --step-dir <…_fused> --en-model <parakeet_unified_en_pal6.aimodel> \
                 --vad <silero> --manifest a.jsonl,b.jsonl… [--limit 200] [--durations 0.5,1,2,3]
uv run --with numpy --with scikit-learn scripts/lid_eval.py <run>/features.jsonl   # CV accuracy, cascade, weights
# mixed RU/EN calls: live channels, post-call pass (Nemotron/pyannote → per-speaker language), auto captions
uv run --with pyarrow --with soundfile --with numpy scripts/make_mixed_calls.py --ruls <ruls_test.parquet> \
       --libri <data/raw/librispeech_clean_test_500>    # → data/calls_mix, manifests/calls_mix.jsonl (8 calls, 30 min)
soroka-bench call-mix --manifest manifests/calls_mix.jsonl --vad <silero> --asr auto --ru-model … --step-dir … \
       --en-model … --diarizer nemotron|pyannote --nemotron-dir <dir> | --pyannote-dir <dir> [--captions true \
       --captions-mode auto|ru|en]  |  --asr ultra --ultra-model <parakeet_ultra_fp16.aimodel>
uv run --with jiwer --with num2words scripts/score_call_mix.py <run>   # WER per language, language accuracy, timing
# post-call diarization as the app runs it: --normalize (AGC input) --exclusive (non-overlapping turns)
soroka-bench diarize --engine nemotron --dir <nemotron_diar> --file nemotron_diar_offline_fp16.aimodel --bridge 0.5 \
       --normalize --exclusive --manifest manifests/diar_ytru.jsonl --out <run>
# runtime health
soroka-bench leak --model <explicit-state.aimodel> --compute ane --calls 3000
# developer data from the Debug app (Settings → Диагностика → Инструменты разработчика; nothing in Release builds)
python3 scripts/journal_report.py [~/Library/Application\ Support/Soroka-Dev/journal] [--label engine=…]  # P50/P95 per stage
python3 scripts/journal_report.py --compare <journal A> <journal B>   # ±10% regressions (perf_gate rules), exit 1
soroka-bench asr --manifest dev --engine gigaam-rnnt --model … --step-dir …   # dictations captured on this Mac:
                            # ref_text = your edit of the inserted text (read back via AX 10 s later); unlabeled/"bad" skipped
# gates
uv run scripts/check_budget.py --app <Soroka.app>    # app ≤ 40 MB, release packs ≤ 1.5 GB, debug ≤ 20 GB
python3 scripts/make_routing.py [--check]          # cells.json + results/** → SorokaRouter/Resources/routing.json
                            # per cell: fastest variant within δ of the best (WER 0.5 pp, DER 1 pp), lowMemory: lightest;
                            # manual measurements/pins in cells.json; evidence (run ids, sources) in the JSON
```

## Project rules for Core AI (from the findings below)

1. **Never build large inputs with `NDArray(scalars:shape:)`** — it copies element by element (~35 ns/element). Use
   `NDArray.copying(_:shape:scalarType:)` / `overwrite(with:)` (one memcpy). Tiny scalars (token ids, flags) are fine.
2. **Recurrent/KV state: feed the previous call's output arrays straight back** (Parakeet LSTM, LS‑EEND) or update a
   persistent array in place (Whisper KV cache). Never rebuild state from Swift arrays per step.
3. **ANE only for static-shape fp16 assets**; compressed weights (int4/pal4) are slower on ANE and can abort it.
   Dynamic shapes run on CPU (ANE falls back and re-specializes per length).
4. **Validate inputs against the descriptor** before calling (wrong dtype/shape aborts the process) — `CoreAIRunner` does this.
5. **Preallocate outputs on ANE/GPU** (IOSurface leak) — `CoreAIRunner.run`; `call()` (runtime-allocated) is for CPU runners.
6. **Profile per stage** (`PerfRecorder` keys `<area>.<stage>_ms`) before optimizing — the 155 ms/token Whisper bug
   was invisible in the end-to-end number.

## Core AI findings (macOS 27.0, build 26A428)

| Issue | Evidence | Mitigation in code |
|---|---|---|
| Runtime-allocated outputs leak IOSurface memory on ANE/GPU (~18 KB/call); process aborts after ~10–16k calls | `leak` suite: 18.47 KB/call (ANE) vs 0.01 (CPU); Silero VAD agent crashes | `CoreAIRunner` reuses preallocated outputs via `outputViews` → 1.3 KB/call residual on ANE |
| Wrong input dtype/shape → Swift assertion inside CoreAIRuntime kills the process (no thrown error) | 3 Python crashes during conversion | `CoreAIRunner.makeInput` validates rank/dims/dtype against the function descriptor and casts to f16 |
| ANE is used only for static shapes; dynamic assets fall back and re-specialize per new length (~0.5–1 s) | GigaAM dynamic on "ANE": cold P50 573 ms; static buckets `main_s5…s30`: P50 16 / P95 32 ms | Static-bucket asset on ANE (audio zero-padded to bucket); dynamic assets on CPU with 0.5 s length grid |
| Compressed weights (int4/pal4) are slower than fp16 at run time | idle machine: int4 58/165 ms vs fp16 28/70 ms (5/15 s clips) | Size ↔ speed trade-off decided by the Pareto rule in `make_routing.py` |
| Core AI GPU path crashed inside MPSGraph in Python converter processes (mostly Whisper decoder, under heavy machine load) | 8 Python aborts; **not** reproduced in Swift: GigaAM on GPU ran 36+ calls fine (P50 73 ms) | **Temporary** for converter scripts only. GPU stays a first-class target (LLM, pyannote); bench runs GPU in a crash-isolated subprocess and records crashes per model. Open: minimal Swift repro → Apple Feedback |
| Tiny stateful models are slower off-CPU | Silero VAD: CPU 66 µs vs ANE 661 µs per window | VAD on `cpuOnly` |
| "Preferred Neural Engine" is not GPU-free: ops/shapes the ANE can't run fall back to the GPU (MPSGraph) path, which crashes the process | 3 more aborts at 02:52 (Whisper decoder, ANE requested, crash in MPSGraph) | Compute unit is chosen per model by the bench (CPU / ANE / GPU), each candidate run crash-isolated; a model ships on a unit only after a clean long run there |
| **CPU backend computes a batched matmul with inner dim 1 incorrectly** (`[448,1] @ [20,1,64]` → garbage) | Whisper decoder looped on repeated words | Avoid K=1 matmuls in exported graphs (Whisper: cache slot write via `where(mask, row, cache)`); parity tests must cover every compute unit we ship on |
| One `.aimodel` with several large functions crashed at load; ANE compiler rejects some HF patterns (`anec.scaled_elementwise` shape error) then "ANE Program load failed — no memory" → SIGSEGV | Whisper combined asset, default options | One function per asset for big models; re-implement offending modules |
| `~/Library/Caches/coreai-cache` grows without bound during development: every (asset × variant × compute unit × options) specialization is persisted; reached 79 GB in a few hours of conversions (multi-GB assets, many sweeps) and filled the disk | `du` on the cache: 64 GB Python runtime entries + 15 GB compiler entries; app/bench entries only 2.6 MB | Runner uses the default cache policy (purge on storage pressure / asset change), not `.persistent`; sweeps specialize once per unit; track specialization-cache size as a bench metric |
| **`x * rsqrt(sum(x*x) + eps)` miscomputed ≈ √D× too large** (apparently fused as RMS norm with mean instead of sum) | Qwen3.5 GDN q/k L2-norm (D=128): rec state 11.2× off → NaN after 3 steps | Write it as `x / sqrt(sum(x*x) + eps)`; repro `Tools/convert/qwen/tests/debug_layers.py` |
| Multi-entrypoint assets segfault at load on the CPU backend (libBNNS) | Qwen 4-entrypoint asset: 4 crashes, also with a single entrypoint loaded; single-entrypoint assets of the same model load fine (also seen with Whisper) | One function per asset until isolated |
| A stale cache entry (artifacts purged) loads as a "hit" but its functions fail with `nilError`; `deleteEntry` fails with "assets still in use" while the cached model is referenced | GigaAM ANE asset after a manual cache purge | `CoreAIRunner.loadFunctions` releases the cached model, purges the entry and re-specializes (`model.cache_recovered` metric) |
| **Specialization cache is per bundle ID / process name and per OS build**: first launch after install or an OS update re-specializes everything; GigaAM rnnt pal6 on ANE takes **121 s** (≈ 63 s MPSGraph compile + ≈ 58 s ANECompilerService), pyannote segmentation on CPU 90 s | probe under fresh binary names (2026-10-06) | AOT `.aimodelc` + CPU bridge + background prewarm (below) |
| **AOT `.aimodelc`** (`coreai-build compile --preferred-compute neural-engine --architecture h16g`): `AIModel.specialize(contentsOf: x.aimodelc)` imports it into the cache in 0.1–1.2 s, outputs **bit-identical** to JIT (GigaAM 5 buckets, Smart Turn, Parakeet); the import is an APFS clone (no extra disk). But it holds ANE *LLIR*, not final ANE code: on a device whose ANE compiler cache is cold the first load still runs ANECompilerService (GigaAM ≈ 58 s; pyannote embedding 1.3 s vs 0.08 s warm) | `CoreAIRunner` runner-load / probe, ANECompilerService CPU sampled | `CoreAIRunner` prefers `<name>.<arch>.aimodelc` for ANE runners; `cpuBridgeAfter` serves from a CPU specialization (GigaAM 4.2 s cold, 27 ms per 5 s) until the ANE is ready |
| `.aimodelc` for another architecture throws `AIModelError.incompatibleCompiledAssetArchitecture`; one compiled for ANE but loaded with CPU options is re-specialized (0.5 s vs 0.09 s); `--min-deployment-version 27.1` still loads on 27.0; `--preferred-compute none` puts small models on the **GPU** (Silero 1.6 ms vs 0.1 ms CPU) — there is no CPU AOT target | probe | AOT only for ANE runners; any thrown error → JIT; sourceHash in `metadata.json` must equal the asset's `main.hash` |
| **A damaged `.aimodelc` aborts the process** (`std::bad_alloc` in specialize, nothing thrown) | emptied `resources.bin` | `AOTModel.CrashGuard`: marker file around the AOT load; after 2 unfinished loads that `.aimodelc` is skipped |
| ~~Multi-function assets with LUT weights don't share weights~~ → **the Parakeet Unified pal6 encoder never compiled for the ANE**: `ANECCompileOffline() failed` → silent GPU (MPSGraph) fallback with dense weights per function (9.6 GB `.aimodelc`, ~25 s load every launch). A LUT weight behind `nn.Linear`'s `transpose` is miscomputed on the ANE (corr 0.993 for one layer) and from ~4 layers fails the ANE compiler; in-graph `floor(idx/chunk)` mask math gave wrong attention masks when run from Swift | `parakeet/RESULTS_split.md` (bisection, ANE vs CPU outputs) | Check `binary_0.llir.bundle` in every `.aimodelc`. Linears as 1×1 convs (`fastconformer.LinearConv`), static masks as constants, one streaming function per asset: 515 MB `.aimodelc`, 0.19 s warm load, 14 ms/hop on the ANE |
| **ANE compiler rejects a large flattened axis**: the Transformer-XL relative shift `reshape(1, h, T·(2T−1))` compiles at T = 63 / 77 encoder frames but fails from T = 188 (Parakeet 15 s bucket, 70 500 elements) → `ANECCompileOffline` `CompilationFailure` → silent GPU fallback | 1-layer probes, `parakeet/probe_offline.py` | `fastconformer.rel_shift`: same shift per block of rows, each flattened block ≤ 16 384 elements (bit-exact); offline 5/15/30 s compile for the ANE (632 MB `.aimodelc`, weights shared) |
| **ANE applies a time pad mask to the wrong frames in a `[1, C, T, F]` layout**: `x * mask[None, None, :, None]` (Parakeet subsampling, zero-padded static bucket) — ANE vs CPU corr ≈ 0 on encoder frames 16–21 of 29 with 1 layer; whole asset WER 31 % on ANE vs 3.35 % on CPU. Same graph with time last (`[1, C, F, T]`, mask `[None, None, None, :]`) is exact (corr 0.9999). Not the floor math, not the fp16/int32 `length` input, not the key/conv masks (bisected) | `parakeet/probe_offline.py --parts sub|key|conv --layout tf|ft` | Pad masks only over the last axis (`fastconformer.SUB_LAYOUT = "ft"` for static buckets and, since v3, the streaming window: a padded ramp-up window was corr −0.05 → 0.99996). The int32 `length` input's cast is not an ANE op ("ANE I/O op can only do F16 MemRef <-> F32 Tensor cast") → fp16 `length` (Swift rounds odd counts up: same masks, exact in fp16) |
| **A cold first ANE load of a large graph can hang the whole machine**: `ANELargeModelCompilerService` 11 min for the Parakeet offline asset (3 × 24 layers) once; another full-graph compile stuck in state U for 30+ min froze WindowServer/GPU (forced reboot) | 2026-10-06 | Bisect on 1–2-layer probes (compile 1–2 s, load ≤ 7 s), one ANE load at a time, hard per-process timeout; full-graph ANE compile/first load only when the machine is otherwise idle, never in parallel with other agents |
| **Swift repro of the ANE/MPSGraph abort**: int4 (per-block) Whisper encoder `[1,128,3000]` with preferred Neural Engine → `ANERegion.mm:414 failed assertion: ANE inference operation failed (Code=-19)` on the 2nd inference; the fp16 asset runs fine on ANE (556 ms vs 960 ms CPU) | `soroka-bench asr --engine whisper --model …turbo_int4_encoder.aimodel --compute ane` | fp16 for ANE assets; report to Apple with this repro |
| `NDArray(scalars:shape:)` copies element-by-element through a generic Sequence (~35 ns/element) | Whisper: 155 ms per decode step rebuilding the 4.6 M-element KV cache vs 5 ms for the model call | `NDArray.copying` / `overwrite(with:)` (one memcpy via `mutableView`) everywhere; Whisper KV cache updated in place → 4.7 s → 1.1 s per utterance; GigaAM 16–20 → 8 ms |
| CPU backend segfaults at load on any graph computing `softplus(a + dt_bias)` with more than one token (Qwen3.5 GatedDeltaNet prefill/verify); decode (N=1) loads | Qwen agent bisection: single-/multi-function prefill/verify assets, exit 139 | Fold `dt_bias` into the weight matrix (extra constant-1 input) and write softplus by hand; multi-function assets then load fine (weights shared across functions) |
| Weight palettization made at the **torch level** (`KMeansPalettizer` w6/w8) aborts on the first ANE inference on M4 (`Unsupported mps.dequantize_lut op for this ANE architecture`, `ANERegion.mm:414 Code=-19`); the **same LUT applied after conversion** (`coreai_opt.coreai_utils.palettize_weights` on the Core AI program) runs on the ANE and is *faster* than fp16 (GigaAM 5 s bucket 8.5 → 6.3 ms) | Tools/convert/gigaam/RESULTS_palettize.md | Palettize post-conversion only; k-means can produce NaN centroids on weights with huge outliers (Parakeet: 15 matrices) — keep those fp16 |
| On macOS 27 the built-in keyboard's 🌐/Fn key with "Press 🌐 key to: Do Nothing" produces **no CGEvent at all** (neither session- nor HID-level taps see flagsChanged keycode 63); the "Do Nothing" choice also deletes `AppleFnUsageType` | live test 2026-10-05, event-tap logs | `FnKeyMonitor` also reads Fn from the keyboard via IOHIDManager (Apple top-case page 0xFF, usage 0x03), deduplicated with the event tap |
| Event taps on macOS 27 are gated by **two different permissions**: a fresh ad-hoc app with neither permission gets `CGEvent.tapCreate(.listenOnly)` (session and HID, keyboard mask) **created** (keys are then filtered by Input Monitoring), while `.defaultTap` (active, filtering) returns **nil** at both levels: active taps need Accessibility trust (`AXIsProcessTrusted`), not Input Monitoring | `TapProbe.app` launched via `open` (own TCC identity), 2026-10-06; delivery of real right-⌥ presses with Accessibility only needs a manual key press (README of the change: manual check) | Hotkey choice: Fn = listen-only tap + IOHIDManager (Input Monitoring); right ⌥ / right ⌘ = pass-through `.defaultTap` (Accessibility only, already needed for insertion) |
| Process tap by **bundle IDs** (`CATapDescription.bundleIDs`, Safari + `com.apple.WebKit.GPU`) creates the tap and aggregate device without error but the IO proc is **never called** (0 callbacks in 2 s while a video plays); a global tap excluding Soroka works | live test 2026-10-05, `ProcessTapCapture.ioCallbacks` | Captions-only for browsers uses the global tap (`captionsBundleTap` default re-enables the bundle tap for experiments). Call recording from browsers still uses bundle IDs — to verify |
| A plain `[1, T, C]` Transformer (Linear + `matmul` attention, 31 layers, T = 541) on "ANE" runs mostly through the GPU path (≈ 200 ops GPU-only, ANE↔GPU hops every layer): 294 ms/step | Nemotron 3 Diarization, `Tools/convert/nemotron_diar/placement.py` (residency from `SpecializationOptions.with_debug`) | Author Transformers for the ANE in the ml-ane-transformers layout (`[1, C, 1, S]`, 1×1 conv, per-head einsum, keys on axis 1, LayerNorm by hand): 21.8 ms/step, all ops on the ANE, CPU also 616 → 63 ms (`nd_model.StepANE`) |
| After the forced reboot (stuck ANELargeModelCompilerService), the cached ANE programs of GigaAM rnnt pal6 **10–30 s buckets return garbage** (ANE vs CPU corr 0.34 on `encoder_10s`) while the 5 s bucket and all buckets on the CPU are correct; a fresh compile of the same graph is correct (0.993) — bad entries in the ANE compiler's own cache, not coreai-cache | 2026-10-06, `gigaam/probe_buckets.py` + `runner-load --dump` | New asset `e2e_rnnt_pal6_v2` (new programs; linears as 1×1 convs like Parakeet, attention in query blocks): all 5 buckets on the ANE, FLEURS-ru 100 WER 4.95, encoder P50 25 ms; `aneMaxFrames` default = all buckets again (`SOROKA_ANE_MAX_FRAMES=499` keeps the CPU workaround) |
| **ANE regions are nested**: `binary_0.llir.bundle/<first function>_ANE_region….bc/h16g/*.mlir.bc` lists one file per function; the top level shows only the first | misread during the GigaAM bisection | Count `*.mlir.bc` recursively when checking for GPU fallback |
| Shared-weight Parakeet asset (4 functions, 576 MB) first ANE load: ANELargeModelCompilerService ~22 min, state U most of the time, then finished by itself (no reboot); warm loads afterwards 0.02–0.35 s | 2026-10-06, `parakeet/RESULTS_split.md` v3 | Never compile it while anything else uses the ANE; first load on an idle machine (CPU bridge covers the app); probe 1–2-layer sub-graphs first |
