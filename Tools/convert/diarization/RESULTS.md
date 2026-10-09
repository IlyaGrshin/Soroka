# Speaker diarization → Core AI: results

> **0.2.5:** the Core AI runtime and this directory's exporter (`.aimodel`, coreai-torch / coreai-opt) were removed; only this record of the measurements remains. Everything below is historical.

Two diarization stacks exported for the Core AI runtime (`coreai-torch 0.4.3`,
`coreai-opt 0.3.0`, `coreai-core 1.0.0b3`, torch 2.13, pyannote.audio 4.0.7), on an Apple M4
under macOS 27. Other heavy jobs were running at the same time, so all timings are indicative.

| | pyannote community-1 | LS-EEND |
|---|---|---|
| Type | offline: segmentation, embeddings, then VBx clustering | streaming end-to-end, one 100 ms step per call |
| Graph(s) | segmentation and embedding as `.aimodel`; clustering in numpy (and later in Swift) | one step function with explicit state tensors |
| DER on AMI ES2004a (collar 0) | **18.86 %** with Core AI (original pyannote: 18.76 %) | 36.99 % (DIHARD-III checkpoint, out of domain); the AMI checkpoint gets 18.0 % in torch |
| Speed on CPU | RTFx 14–35 for the whole pipeline | 4.8–7.6 ms median per 100 ms step (RTFx 13–20) |

`apple/coreai-models` has no recipe for diarization, pyannote or speaker embeddings (it has
whisper, parakeet and wav2vec2), so both exports are written from scratch here. I only borrowed
the export, quantization and runtime patterns from `../gigaam` and from coreai-models.

---

## 1. Sources and licensing

* **pyannote/speaker-diarization-community-1** is gated, and this machine has no HF token. I
  downloaded it from **`pyannote-community/speaker-diarization-community-1`** instead. That repo is
  ungated and run by the pyannote team. I checked that every file is byte-identical to the gated
  repo by comparing the LFS sha256 values from the HF API:
  * `segmentation/pytorch_model.bin` 7ad24338…
  * `embedding/pytorch_model.bin` 6f10ff60…
  * `plda/plda.npz` 9b77bcd8…
  * `plda/xvec_transform.npz` 325f1ce8…
  * `config.yaml` blob 4022db43…

  The weights are CC-BY-4.0, so attribution is required. The PLDA comes from BUT Speech@FIT.
* **LS-EEND** code and weights come from `github.com/Audio-WestlakeU/FS-EEND`, folder
  `LS-EEND/`, under the MIT licence. The checkpoints are the Google-Drive files linked from the
  upstream README. I downloaded `dih3`, `ch`, `ami` and `simu`; the export uses `dih3`, which is
  also FluidAudio's default. The Lightning `.ckpt` pickles a `defaultdict`, so it has to be
  loaded once with `weights_only=False` (trusted upstream file). After that the tensors are saved
  to `.cache/ls_eend/*.tensors.pt` and every later load uses `weights_only=True`.
* FluidAudio (`FluidInference/ls-eend-coreml`, `speaker-diarization-coreml`) was used only as a
  reference for pre- and post-processing.
* **Test audio:**
  * Two synthetic conversations made with macOS TTS voices: `tts_2spk` (Milena + Daniel, 32 s)
    and `tts_4spk` (Milena, Samantha, Daniel, Karen; 72 s, three deliberate overlaps). The
    reference RTTM comes from where each utterance was placed plus an energy VAD on its clean
    clip, with pauses under 0.3 s bridged. The voice Yuri is not installed.
  * **AMI ES2004a** (Mix-Headset, 17.5 min, 4 speakers, CC-BY-4.0) with the pyannote
    AMI-diarization-setup `only_words` reference RTTM.

## 2. Deliverables

All paths are under `Tools/convert/diarization/`. `.aimodel` files are gitignored.

| File | Size | I/O |
|---|---|---|
| `out/pyannote/pyannote_segmentation_fp16.aimodel` | 7.4 MB | `audio` f32 [1,1,160000] → `log_probs` f16 [1,589,7]. LSTM fully unrolled; **recommended**, fastest on CPU. |
| `out/pyannote/pyannote_segmentation_loop_fp16.aimodel` | 3.0 MB | Same I/O. LSTM written as a `while_loop` (19 steps per iteration): tiny graph and instant load, but slow on CPU. |
| `out/pyannote/pyannote_embedding_fp16.aimodel` | 13 MB | `fbank` f32 [1,998,80] (raw Kaldi fbank) + `masks` f32 [1,3,589] → `embeddings` f16 [1,3,256]. One ResNet pass covers all 3 local speakers; CMN, mask resampling and weighted stats pooling are inside the graph. |
| `out/pyannote/pyannote_embedding_int8.aimodel` | 6.4 MB | Same I/O, int8 per-channel weights. |
| `out/pyannote/plda.json`, `plda.npz`, `plda_*.f64` | 0.8 MB | x-vector transform (mean1, LDA 256→128, mean2) and PLDA (mu, eigen-resolved `tr`, `psi`). Swift needs no eigensolver. |
| `out/pyannote/fbank_mel_filters.f32`, `fbank_window.f32` | | Kaldi fbank constants: mel [80,257] and Hamming window [400]. |
| `out/pyannote/pipeline.json` | | Full pipeline spec: chunking, powerset mapping, speaker count, aggregation, embedding mask rule, VBx/AHC parameters, assignment, reconstruction, binarization, fbank front-end. |
| `out/ls_eend/ls_eend_dih3_step_fp16.aimodel` | 21 MB | One 100 ms step with explicit state I/O (see `model.json`). |
| `out/ls_eend/ls_eend_dih3_step_int8.aimodel` | 11 MB | Same, int8 weights. |
| `out/ls_eend/model.json`, `frontend_mel_23x129.f32`, `frontend_window_200.f32` | | I/O, state shapes, driver loop, front-end and post-processing. |
| `out/testdata/*.rttm` | | Reference RTTMs. |
| `out/{pyannote,ls_eend}/rttm/*.rttm`, `results.json` | | Every hypothesis RTTM plus all metrics and timings. |

### Scripts (all run with `uv run <script>` from this folder)

* `make_test_audio.py --ami`: builds the test set.
* `pyannote_original.py`: original PyTorch pipeline. Caches its intermediate results for comparison.
* `export_pyannote.py`: exports the models, PLDA, front-end files and `pipeline.json`.
* `pyannote_models.py`: the export-friendly re-authored PyanNet and WeSpeaker.
* `reference_pipeline.py`: **Python reference implementation that uses only the `.aimodel`
  files plus numpy.** It covers the Kaldi fbank, chunking, powerset decoding, speaker count,
  embedding masks, centroid AHC, PLDA, VBx, Hungarian assignment, reconstruction and
  binarization. This is the blueprint for the Swift port.
* `evaluate_pyannote.py`: numpy self-checks, isolated Core AI runs and DER.
* `ls_eend_models.py`: the step re-authoring. `export_ls_eend.py` exports it,
  `ls_eend_stream.py` is the numpy front-end plus streaming driver (Core AI or `--torch`), and
  `evaluate_ls_eend.py` scores it.
* `coreai_rt.py`: defensive runtime wrapper. Every Core AI load or inference runs in a
  subprocess, inputs are checked against the function descriptor (names, dtype, exact shape,
  finiteness), arrays are made contiguous and cast explicitly, and only one inference is in
  flight per process.

## 3. pyannote community-1: accuracy

DER from `pyannote.metrics`, with overlap scored (`skip_overlap=False`). "vs orig" is the DER of
our RTTM scored against the original pipeline's RTTM, i.e. how far the port is from the
original. Everything Core AI runs CPU-only.

| File | Original pyannote (torch) DER / collar 0.25 | Core AI (seg fp16 + emb fp16) | Core AI (seg fp16 + emb int8) | vs orig (fp16 / int8) | Speakers (ref / orig / ours) |
|---|---|---|---|---|---|
| tts_2spk | 5.90 % / 4.71 % | 6.15 % / 5.06 % | 6.15 % / 5.06 % | 0.39 % / 0.39 % | 2 / 2 / 2 |
| tts_4spk | 47.52 % / 44.30 % | 47.45 % / 44.30 % | 47.45 % / 44.30 % | 0.29 % / 0.29 % | 4 / 2 / 2 |
| **ami_es2004a** | **18.76 %** / 14.38 % | **18.86 %** / 14.52 % | 18.83 % / 14.52 % | 0.85 % / 0.97 % | 4 / 5 / 5 |

How the port compares step by step with the original pyannote run:

* **Segmentation:** the frame-wise powerset argmax matches on 99.6–99.8 % of frames
  (fp16 against fp32).
* **Embeddings (fp16):** mean cosine similarity with the originals is 0.9999 on tts_2spk and
  0.993 on AMI. The few low values (minimum 0.13) are local speakers whose masks changed
  because of the 0.3 % segmentation flips; they do not change the outcome. int8 averages 0.989
  on AMI.
* **Numpy parts:** the Kaldi fbank is within 4.7e-4 of torchaudio. My numpy centroid-linkage
  plus `fcluster` gives the same partitions as scipy on 3 random sets.
* **While-loop segmentation:** gives 6.15 % DER on tts_2spk (frame agreement 99.8 %), the same as
  the unrolled model.

Both systems find only 2 of the 4 speakers in `tts_4spk`. The original pipeline does the same
thing, so this is a property of community-1 on these TTS voices, not a conversion error.

## 4. pyannote community-1: timings (CPU only)

Times are median / p95 in ms. The first call is excluded.

| | tts_2spk | tts_4spk | AMI (17.5 min, 1 040 chunks) |
|---|---|---|---|
| Segmentation per 10 s window (fp16, unrolled) | 7.2 / 7.5 | 7.1 / 7.4 | 10.7 / 16.4 |
| Embedding per chunk (3 speakers, one call), fp16 | 17.2 / 18.3 | 20.3 / 25.4 | 33.7 / 99.4 (load spikes) |
| Embedding per chunk, int8 | 17.3 / 20.3 | 22.5 / 27.1 | 74 / 126 (int8 is not faster on CPU) |
| numpy Kaldi fbank per chunk | 2.6 | 3.1 | 5.0 |
| Clustering (numpy AHC + VBx + assignment) | 0.01 s | 0.02 s | 5.6 s (O(n³) numpy AHC on about 2 000 embeddings) |
| **Whole pipeline RTFx** (fp16 embedding) | 32.8 | 35.3 | 13.7 |
| Original pyannote (torch CPU, 4 threads, under load) RTFx | 1.2 | 0.8 | 0.8 |
| While-loop segmentation, CPU | 242 ms per window | | |

**Load time:** the first specialization of the unrolled segmentation on CPU takes **about
150 s**. The 4 712-cell unrolled LSTM graph is big. It is cached in
`~/Library/Caches/coreai-cache`, so later loads take about 0.02 s. The embedding model loads in
under 0.4 s. For the app this means either prebuilding with `xcrun coreai-build compile` (I did
not test this; it has no explicit CPU option) or warming the cache once in the background.

### Compute units

Following the coordinator's rules, all final numbers are **CPU only** (`SpecializationOptions.cpu_only()`).
Earlier exploratory runs on a scratch model that contained only the 4-layer BiLSTM, before the
GPU/ANE ban, gave:

| Scratch BiLSTM variant | CPU | GPU | ANE |
|---|---|---|---|
| Fully unrolled (torch decomposition) | 8.6–10 ms (load 648 s) | 826 ms (load 144 s) | 713 ms (load 564 s) |
| Unrolled, fused directions (my version) | 8.8 ms (load 263 s) | 541 ms | n/a (stopped) |
| `while_loop`, 1 step per iteration | 170 ms | 63 ms | **segfault at load (exit 139)** |
| `while_loop`, 19 steps per iteration | 237 ms | 49 ms | not tried |

Conclusions:
* Core AI has no native LSTM op, so the LSTM must be unrolled or looped.
* The CPU with the unrolled graph is the clear winner.
* The ANE gains nothing for this recurrence.
* The ResNet embedding is a natural ANE candidate (static shapes), but it was **not tried**,
  because of crash 1 below.

## 5. LS-EEND (DIHARD-III checkpoint): accuracy and timings

Settings:
* Threshold 0.5, 11-frame median filter, as in `make_rttm`.
* DER is computed with collar 0 and with collar 0.25.
* "vs torch" means the original FS-EEND fp32 streaming code. My step module matches it to
  9.5e-7 in fp32.

| File | torch fp32 DER (c0 / c0.25) | Core AI fp16 | Core AI int8 | Activity agreement with torch (fp16 / int8) | Max probability difference (fp16 / int8) |
|---|---|---|---|---|---|
| tts_2spk | 3.96 % / 1.33 % | 3.96 % / 1.33 % | 3.96 % / 1.33 % | 100 % / 100 % | 0.006 / 0.059 |
| tts_4spk | 46.92 % / 43.69 % | 46.92 % / 43.69 % | 46.92 % / 43.69 % | 99.99 % / 99.97 % | 0.007 / 0.030 |
| ami_es2004a | 36.94 % / 33.02 % | 36.99 % / 33.06 % | 36.82 % / 32.89 % | 99.98 % / 99.85 % | 0.057 / 0.329 |

* DER of the Core AI fp16 output scored against the torch output on AMI is 0.2 %.
* AMI with the DIHARD-III checkpoint is out of domain. With the **AMI checkpoint** (torch,
  no median filter, as the upstream README recommends for AMI) DER is **18.0 %** on ES2004a,
  close to pyannote's 18.8 %. The DIHARD-III checkpoint gives 38.3 % without the median filter.
  Exporting the AMI checkpoint is one command, `uv run export_ls_eend.py --ckpt ami`. I did not
  run it, to avoid adding another Core AI specialization while the disk was full.

Timing per 100 ms step (CPU, median / p95). Each call includes about 1.8 MB of state copied in
and out through Python.

| | tts_2spk | tts_4spk | AMI |
|---|---|---|---|
| torch fp32 (original module) | 21.2 / 26.3 ms | 22.8 / 29.8 ms | 16.6 / 42.9 ms |
| Core AI fp16 | 7.6 / 8.9 ms | 6.9 / 8.4 ms | **4.8 / 6.8 ms** (RTFx 19.7) |
| Core AI int8 | 7.5 / 9.7 ms | 5.1 / 5.7 ms | 5.2 / 10.6 ms |

Load time is 0.36 s the first time and 0.01 s from cache. Algorithmic latency is
0.9 s (the k=19 smoothing conv) plus 70 ms of splice lookahead.

**State design:** the state is passed as explicit f32 tensors rather than Core AI `state_names`,
so the graph is stateless: Swift can snapshot or restore it and run several streams. The
retention normalizer counts frames (36 000 after an hour) and must stay f32, because fp16
cannot count past 2 048. The model therefore does all state arithmetic in f32 and everything
else in fp16.

**Front-end:** the original `extract_fbank` really uses n_fft = next_pow2(200) = 256 with
centered, zero-padded STFT. Both FluidAudio's metadata and the yaml say 1024. `model.json`
documents the actual behaviour, and the numpy front-end matches the original to 8e-4.

## 6. Crashes, blockers and caveats

**Crashes.** Each one was recorded once and never retried:
1. `pyannote_embedding_fp16.aimodel` loaded with the **default** specialization (no options),
   at 03:07. The ANE program load failed with "no memory (transient; retry under lower memory
   pressure)", then MPSGraph hit `failed assertion 'Error occurred when loading ANE module'`,
   and the process aborted (SIGABRT, no Python traceback). Since then every run is CPU-only and
   in a subprocess.
2. Scratch `while_loop` LSTM loaded with **preferred Neural Engine**: segfault (exit 139)
   during load, around 02:52. Other scratch GPU/ANE sweeps around that time may also have
   produced crash dialogs.

**Disk.** Core AI persists every specialization in `~/Library/Caches/coreai-cache`, and that
cache was 70–79 GB for all agents together. I hit ENOSPC once and stopped. Each final asset was
then specialized exactly once, CPU-only. I deleted nothing outside this folder.

**Not implemented in the reference pipeline:**
* The KMeans path that is used only when `num_speakers` / `min_speakers` / `max_speakers` force
  a different count. It is described in `pipeline.json`.
* Speaker-count constraints in general.
* Tie-breaking in the brute-force assignment can differ from scipy's
  `linear_sum_assignment` on exact ties (I have not seen this happen).

**Other caveats:**
* **int8:** fine for the embedding (+0.07 pp DER on AMI) and for LS-EEND (−0.1 pp on AMI, but
  probabilities differ by up to 0.33). It brings **no speed gain on CPU**, so ship int8 only to
  save size. Segmentation was not quantized: its LSTM weights are constants (about 1.5 MB) and
  the savings would be negligible.
* **CPU K=1 matmul bug** (from the coordinator): avoided. The retention outer product is a
  broadcast multiply, and parity confirms it.
* The `coreai-opt` global fp32→fp16 cast does **not** reach inside `while_loop` bodies; it
  produces an MLIR type error. That is why the models are authored directly in fp16, with
  explicit f32 islands for the instance norms over 160 000 samples, CMN, stats pooling and the
  retention state.
* Timings were measured while other conversions were running, so p95 values (especially on
  AMI) include contention.

## 7. Swift porting notes

* **pyannote:** follow `pipeline.json` together with `reference_pipeline.py`. For each 10 s
  chunk, starting every 1 s with the last chunk zero-padded:
  1. Run segmentation, then argmax → powerset → binary [589,3].
  2. Compute the Kaldi fbank of the same chunk (constants are in the `.f32` files).
  3. Build masks: use the clean mask if it has more than `min_num_frames` frames, otherwise the
     full mask.
  4. Make one embedding call per chunk.

  When all chunks are done:
  1. Compute the speaker count by overlap-add and rint.
  2. Run clustering: filter embeddings, then centroid AHC (threshold 0.6), then PLDA, then
     VBx (Fa 0.07, Fb 0.8, 20 iterations), then centroids.
  3. Assign speakers with a constrained 3×K brute-force match.
  4. Reconstruct with top-`count` per frame.
  5. Binarize on frame centers.
* **LS-EEND:** resample to 8 kHz, then compute the STFT (256 points, hop 80, Hann 200
  centered), mel 23, log10, cumulative mean normalization, splice ±7 and keep every 10th frame.
  * Call `step` once per frame with `decode = t >= 9`.
  * Feed the `new_*` outputs back as state after every call.
  * At the end, flush with 9 calls using `ingest = 0`.
  * Speakers are slots 1–11 of `logits` (= `probs` columns 0–10).
