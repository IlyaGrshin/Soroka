# Smart Turn v3.2 → Core AI (semantic end of utterance for dictation)

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

Source: [`pipecat-ai/smart-turn-v3`](https://huggingface.co/pipecat-ai/smart-turn-v3) (HF, last update 2026-01-07), code
[`pipecat-ai/smart-turn`](https://github.com/pipecat-ai/smart-turn). **License BSD-2-Clause** (model card and repo
LICENSE, © Daily). Latest is **v3.2**. HF ships ONNX only: `smart-turn-v3.2-gpu.onnx` (fp32, 32 MB) and `-cpu.onnx`
(int8 static quantization, 8.7 MB).
Architecture (`train.py: SmartTurnV3Model`): Whisper-tiny encoder (4 layers, d=384, 80 mels,
`max_source_positions=400`) → attention pooling → MLP classifier → sigmoid. 8.0 M params.

```sh
# big outputs (ONNX, weights, .aimodel, fixtures, sweep results) outside git:
export SMART_TURN_OUT=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/smart_turn/out
export SOROKA_BENCH_DATA=<repo>/Bench/data
uv venv .venv-ref && uv pip install --python .venv-ref onnx onnxruntime numpy transformers==4.57.3 soundfile huggingface_hub
.venv-ref/bin/python reference.py        # download, weights → npz, ONNX reference probs/features on test clips
../.venv/bin/python export.py --variants fp16 && ../.venv/bin/python export.py --variants fp32   # one process each
../.venv/bin/python parity.py            # each (variant, unit) in its own subprocess, one attempt
../.venv/bin/python dump_fixtures.py     # fixtures for the Swift parity test
SOROKA_SMART_TURN_DIR=$SMART_TURN_OUT swift test --filter SmartTurn   # (in Packages/SorokaKit)
../.venv/bin/python make_eval_sets.py --manifests <repo>/Bench/manifests
zsh run_eval.sh <results> <speed> "<sets>" "<configs>"; ../.venv/bin/python analyze.py --manifests … <results>
```

## Conversion

- The PyTorch module is rebuilt (`model.py`) with HF `WhisperEncoder` (eager attention) + the pooling/classifier
  heads; weights come from the fp32 ONNX initializers. Named tensors map 1:1; the q/k/v/out/fc1/fc2 MatMul weights are
  anonymous (`val_N`, stored [in, out]) and were mapped by graph order (`onnx_graph_dump.py`).
  **Rebuild vs ONNX fp32: max |Δp| 1.3e-5 over 46 clips.**
- Front end reproduced in numpy (`common.log_mel`) and Swift (`SmartTurnDetector.features`): last 8 s, zero-padded at
  the **start**, waveform normalized to zero mean / unit variance over the whole padded window (`do_normalize=True`),
  Whisper log-mel 80 bins (n_fft 400, hop 160, reflect-centered, power 2, last frame dropped, log10, floor max − 8,
  (x + 4) / 4). numpy vs `WhisperFeatureExtractor`: 1.1e-5; **Swift (`LogMelFrontend`, BLAS DFT) vs reference: 2.4e-5**.
- Asset: `main(input_features[1,80,800]) -> prob[1,1]`, static shape, one function. fp16 15 MB, fp32 31 MB.
- **Core AI CPU-backend bug (new):** the rank-2 head `Linear(384→256) → LayerNorm → GELU → Linear(256→64) → GELU →
  Linear(64→1)` on `[1, 384]` fails to load on `cpu_only` (`AIModelError error 1`, clean error, no crash); ANE loads it.
  Bisected with `cpu_bisect.py` (encoder, pooling, Linear+LayerNorm load; the chain without LayerNorm still fails).
  Same ops on `[1, 1, 384]` (rank 3) load and run fine → the export keeps the head rank-3.

## Parity and speed (M4, macOS 27.0; 46 clips: TTS RU/EN, 60 % prefixes, silence, noise)

| asset | unit | max \|Δp\| vs ONNX fp32 | mean \|Δp\| | decision agree @0.5 / 0.7 / 0.9 | median / P95 ms |
|---|---|---|---|---|---|
| fp16 | **ANE** | 0.017 | 0.0027 | 46 / 46 / 45 of 46 | **1.48 / 1.56** |
| fp16 | CPU | 0.041 | 0.0038 | 46 / 46 / 46 | 3.85 / 4.14 |
| fp32 | CPU | 1e-5 | 0 | 46 / 46 / 46 | 7.15 / 7.80 |
| ONNX int8 (upstream `-cpu`) | ORT | up to 0.45 (silence 0.46 → 0.99) | – | – | – |

Swift end to end (`SmartTurnParityTests`, fp16): ANE max |Δp| 0.017, CPU 0.041, all decisions at 0.5 agree.
Chosen: **fp16 on ANE**. In the pipeline one detector call (Swift front end ~0.7 ms + model ~1.6 ms) costs
`dictation.turn_ms` ≈ 2.3 ms P50 / ~7 ms P95 while GigaAM shares the ANE.

## Dictation pipeline (`DictationOptions.turnDetection`, `SmartTurnDetector`)

At `turnCheckPause` (0.2 s) of VAD silence after speech the detector sees the last ≤ 8 s of the current segment
(trailing silence included), once per pause. P ≥ `turnThreshold` → commit now (the speculative result started at
0.15 s is reused); otherwise the cut waits for `incompletePause` instead of `minPause` (0.35 s). Off by default;
App: `defaults write com.grshn.soroka turnDetection -bool YES` (+ `turnThreshold`), model linked by
`install_dev_models.sh` (`smart_turn`).

Sets (`make_eval_sets.py`, manifests in `Bench/manifests`): `tts_paused_ru` (4 × 3 sentences), `turn_golos_ru`
(15 × 4 spoken requests, 0.7 s gaps), `turn_fleurs_ru` (15 × 3 read sentences, 0.7 s gaps), `turn_hesitant_ru`
(8 TTS dictations with 0.45–0.7 s hesitations inside sentences: «Ну, … вот, … я думаю, что нам надо … перенести…»).
GigaAM e2e_ctc fp16_ane, Silero VAD, release +250 ms. **Mid-cut** = held cut whose position, aligned to the
reference words, is not at a sentence/utterance boundary (`analyze.py`). Segmentation is deterministic (VAD and
detector are awaited inline), so FLEURS was run at `--speed 5`; latency at speed 1 (`results/latency`).

Speech end → segment text ready (held cuts), P50 / P95 ms, real time:

| config | tts_paused | golos | hesitant | detector ms P50 |
|---|---|---|---|---|
| baseline (no Smart Turn, cut at 0.35 s) | 352 / 360 | 352 / 362 | 355 / 962 | – |
| t 0.5, incomplete 0.7 s | 227 / 273 | 232 / 713 | 236 / 707 | 2.7–4.2 |
| t 0.7, incomplete 0.7 s | 229 / 711 | 227 / 713 | 234 / 711 | 4.2–5.0 |
| t 0.9, incomplete 0.7 s | 227 / 711 | 234 / 713 | 239 / 714 | 4.0–4.5 |

Segmentation (held cuts / committed early / mid-cuts; WER of the joined text):

| config | golos (54 boundaries) | FLEURS (60) | hesitant (10 hesitations) | WER hesitant |
|---|---|---|---|---|
| baseline | 54 / – / 2 | 60 / – / 12 | 29 / – / **10** | 10.1 % |
| t 0.5 (incomplete = 0.35) | 55 / 50 / 2 | 69 / 68 / 18 | 29 / 17 / 10 | 10.1 % |
| t 0.7 (incomplete = 0.35) | 55 / 48 / 2 | 67 / 65 / 17 | 29 / 15 / 10 | 10.1 % |
| t 0.9 (incomplete = 0.35) | 55 / 40 / 2 | 63 / 58 / 14 | 29 / 13 / 10 | 10.1 % |
| t 0.5, incomplete 0.7 | 54 / 50 / 1 | 69 / 68 / 18 | 16 / 12 / **0** | 8.1 % |
| t 0.7, incomplete 0.7 | 54 / 48 / 1 | 66 / 65 / 16 | 16 / 12 / **0** | 8.1 % |
| t 0.9, incomplete 0.7 | 54 / 40 / 1 | 60 / 57 / 12 | 16 / 8 / **0** | 8.1 % |

- Early commits save **~120 ms** P50 (352 → ~230 ms: 0.2 s check instead of 0.35 s + 2–5 ms detector; the
  speculative ASR result is already there). WER of the joined text is unchanged on golos/tts/FLEURS (±1–3 words).
- Hesitations: the detector never said "complete" inside a hesitation (P at mid pauses 0.01–0.24, one 0.61 after
  «Купи, пожалуйста,» — `qualitative.py`), so with `incompletePause` 0.7 s all 10 hesitation cuts disappear
  ("Я думаю, что нам надо" | "перенести…", "Что это дея?") and WER improves 10.1 → 8.1 %.
- Cost: a complete phrase scored "incomplete" waits 0.7 s → P95 ≈ 710 ms (≈ 10 % of golos cuts at t 0.7,
  26 % at t 0.9). TTS sentence ends sometimes score low (0.07–0.3 for «Остальное потом.», «…хотел сказать.»).
- FLEURS read speech: lower thresholds add cuts at clause-level pauses that sound final ("Переносчиками являются
  свиньи." | "от которых…"): mid-cuts 12 → 16 (t 0.7) / 12 (t 0.9). Baseline already cuts most of them.
- Detector cost inside the pipeline: 2.3–5 ms P50 (front end ~0.7 ms + ANE ~1.6 ms, shared ANE with GigaAM),
  rare spikes to 40–160 ms while GigaAM occupies the ANE.

**Recommendation:** keep off by default until a live check with real voice (all hesitation data here is TTS); for
the trial use **t 0.7, check 0.2 s, incompletePause 0.7 s** (0.5–0.6 s if the P95 tail feels slow).

## Text cue: GigaAM punctuation fused with Smart Turn (2026-10-07)

Idea from Easy Turn (arXiv 2509.23938): acoustic + linguistic cues together. Their model is not usable (Chinese,
850 MB, 263 ms on an RTX 4090), so the linguistic side is a free zero-model rule over the speculative GigaAM
hypothesis the pipeline already has at the pause (started at 0.15 s, awaited at the 0.2 s check: `turn_text_wait_ms`
P50 0.06 ms in real time, i.e. already done).

`TurnTextRule` (`SorokaText/TurnTextRule.swift`, Russian): ends with `, ; : -` or with a word a Russian phrase does not
end with (conjunctions, prepositions, particles, hesitations: и, а, но, что, чтобы, в, на, по, не, же, бы, ну, вот,
типа, короче…; also when GigaAM put a period after it, «Ну вот.») → **incomplete**; ends with `. ? !` → **complete**
(«Что?» stays complete); otherwise → **neutral**.

### How predictive (offline, 516 pauses ≥ 0.2 s)

Trace run without cuts (`--min-pause 30 --turn-threshold 1.1 --turn-text 1`, every check logged with P, text and the
pause length into `segments.jsonl` → `turn_checks`), labelled by `turn_gaps` / reference punctuation; sets
tts_paused, turn_golos, turn_fleurs, turn_hesitant, fleurs_ru_test_100, golos_crowd_test_1k_100; GigaAM e2e_rnnt pal6_v2.

| cue | at a phrase end | inside a phrase | P(end) |
|---|---|---|---|
| complete (. ? !) | 332 | 119 | 0.74 |
| neutral | 6 | 43 | 0.12 |
| incomplete | 2 | 14 | 0.12 |

- Recall of "complete" at phrase ends is 98 % (332 / 340), but precision is only 74 %: **GigaAM puts a period on a
  truncated phrase too** («Купи, пожалуйста.» | молоко…, «Значит, по бюджету.» | 200 000…). On read speech (FLEURS)
  clause pauses look final (P(end) 0.63); on spoken requests (Golos) 0.81–0.90.
- "neutral" and "incomplete" are reliable "not yet" signals (88 %): hesitations end with «надо», «кажется», «что», «и».
- Within "complete", Smart Turn P separates ends from mid pauses better than any text feature: P < 0.1 → 28 % ends,
  P ≥ 0.9 → 81 %.
- Tiny classifier tried (logistic regression on hashed last-word suffixes, previous word, final punctuation, words
  since the last sentence end; trained on 6.4 k GigaAM hypotheses of FLEURS/Golos with random word-boundary
  truncations + the period GigaAM adds, eval sentences excluded): AUC end-vs-mid among "complete" checks 0.618 alone,
  0.687 multiplied with P vs **0.673 for Smart Turn alone**; 7.4 k weights (~44 KB). Not worth it: dropped.

### Policy (`TurnPolicy.decide`, `DictationOptions.turnTextCue`)

- text incomplete → wait `incompletePause` (0.7 s), whatever P says;
- text complete and P ≥ `turnTextThreshold` (0.7) → commit at 0.2 s;
- text complete and P below → plain `minPause` 0.35 s (this removes Smart Turn's 0.7 s tail on finished phrases);
- text neutral → never early, wait `incompletePause` (`turnHoldOnNeutral`);
- no detector → text alone (complete → now); no text (speculation missing) → detector alone.

Offline simulation picked this over "commit if text complete and P ≥ 0.1" (more mid-cuts on FLEURS: 128 vs 107)
and over letting a high P commit with a neutral text (117 vs 107).

### Real dictation path (`results/text_1007`)

`perf-dictation --engine gigaam-rnnt` (pal6_v2, ANE), Silero VAD, release +250 ms; latency sets at speed 1, FLEURS
sets at speed 5 (segmentation is deterministic; their latency column is not real time). Machine: M4, another agent's
`soroka-bench call-watch` running at the same time, load 2–4.5.

Speech end → segment text (held cuts) P50 / P95 ms, mid-phrase cuts:

| variant | tts_paused (12 ends) | golos (54) | hesitant (10 hesitations) | FLEURS-100 mid | turn_fleurs mid | mid-cuts total |
|---|---|---|---|---|---|---|
| pause rule 0.35 s (default) | 352 / 361, 0 | 352 / 362, 2 | 352 / **960**, 10 | 60 | 12 | 84 |
| Smart Turn 0.7, incomplete 0.7 s | 232 / 715, 0 | 232 / 713, 1 | 236 / 709, **0** | 67 | 16 | 84 |
| text rule alone, incomplete 0.7 s | 222 / 232, 0 | 225 / 385, 3 | 232 / 713, 9 | 79 | 18 | 109 |
| **fusion (text + Smart Turn 0.7)** | **232 / 351**, 0 | **234 / 362**, 2 | 241 / 713, 4 | 60 | 15 | **81** |
| fusion, text threshold 0.5 | 232 / 240, 0 | 232 / 362, 2 | 243 / 713, 4 | 60 | 16 | 82 |

WER of the joined text: tts/golos unchanged; hesitant 8.08 → 5.05 % (fusion and Smart Turn: hesitation cuts gone);
FLEURS-100 5.54 → 5.75 % (9 words vs baseline). Smart Turn call 8.4–9 ms P50 inside the pipeline.

- Fusion keeps Smart Turn's P50 (~232 ms, −120 ms) and removes its 0.7 s P95 tail: P95 equals the pause rule's on
  golos/tts. On hesitations P95 is 713 (a pause scored unfinished that turned out to be the end) — still better
  than the pause rule's 960 there (its cut in the middle of a hesitation makes the next phrase wait).
- Mid-phrase cuts: 81 vs 84 in total; hesitations 4 vs 10 (left: «Купи, пожалуйста.», «Значит, по бюджету.» —
  complete text and P ≥ 0.7); read speech turn_fleurs 15 vs 12 (clause pauses that sound final).
- Text alone is fast (P50 222–232, P95 232–385) but cuts read speech in the middle of sentences (109 mid-cuts).

**Verdict:** fusion meets the bar on these sets (P50 ~232 vs 352 ms, P95 not worse than the pause rule, mid-cuts not
more in total). It needs Smart Turn on. Wired as `turnTextCue` (`defaults write com.grshn.soroka turnTextCue -bool YES`,
with it `incompletePause` = 0.7 s, text threshold = the Smart Turn threshold); off by default until a live check with
real voice (hesitations here are TTS).

```sh
# configs in results/text_1007: baseline, smartturn_t0.7 (= t0.7i0.7), text, fusion_t0.7 (= t0.7i0.7x0.7), fusion_t0.5
RNNT=1 zsh run_eval.sh <root>/latency 1 "tts_paused_ru turn_golos_ru turn_hesitant_ru" "baseline t0.7i0.7 text t0.7i0.7x0.7"
RNNT=1 zsh run_eval.sh <root>/quality 5 "turn_fleurs_ru fleurs_ru_test_100" "baseline t0.7i0.7 text t0.7i0.7x0.7"
python3 analyze.py --manifests ../../../Bench/manifests <root>/latency   # and <root>/quality
```
