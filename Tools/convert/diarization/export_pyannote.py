"""Export pyannote community-1 neural parts + clustering parameters for Core AI.

    uv run export_pyannote.py [--variants fp16 int8] [--skip-models]

out/pyannote/
  pyannote_segmentation_fp16.aimodel        audio [1,1,160000] f32 -> log_probs [1,589,7] f16
                                            (LSTM fully unrolled: fastest on CPU, slow 1st load)
  pyannote_segmentation_loop_fp16.aimodel   same I/O, LSTM as while_loop (GPU, instant load)
  pyannote_embedding_{fp16,int8}.aimodel    fbank [1,998,80] f32 + masks [1,3,589] f32
                                            -> embeddings [1,3,256] f16
  plda.npz / plda.json                      x-vector transform + PLDA (eigen-resolved) for VBx
  fbank_mel_filters.f32, fbank_window.f32   Kaldi fbank front-end constants
  pipeline.json                             full pipeline description for Swift
"""

import argparse
import json
import time

import numpy as np
import torch
from coreai.runtime import AIModelAssetMetadata
from coreai_opt import ExportBackend
from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table

import pyannote_models as pm
from common import OUT, PYANNOTE_GATED_REPO, PYANNOTE_REPO
from pyannote_models import (
    EMB_DIM, FBANK_FRAMES, N_LOCAL_SPK, N_MELS, N_POWERSET, SEG_FRAMES, SEG_SAMPLES,
    EmbeddingCore, SegmentationCore, load_pyannote_models,
)

PDIR = OUT / "pyannote"
LICENSE = "CC-BY-4.0 (pyannote speaker-diarization-community-1 weights)"
SOURCE = (f"https://huggingface.co/{PYANNOTE_GATED_REPO} (files fetched from the byte-identical "
          f"ungated mirror https://huggingface.co/{PYANNOTE_REPO})")


def meta(desc: str) -> AIModelAssetMetadata:
    m = AIModelAssetMetadata()
    m.author = "pyannote (Hervé Bredin, pyannoteAI), WeSpeaker, BUT Speech@FIT; converted for Soroka"
    m.license = LICENSE
    m.model_description = desc + " Source: " + SOURCE
    m.creation_date = int(time.time())
    return m


def int8(module: torch.nn.Module, examples: tuple) -> torch.nn.Module:
    """Weight-only int8 per-channel PTQ (no calibration)."""
    q = Quantizer(module, QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER))
    q.prepare(example_inputs=examples)
    return q.finalize(backend=ExportBackend.CoreAI).eval()


def convert(module, examples, input_names, output_names):
    with torch.no_grad():
        ep = torch.export.export(module, examples)
    ep = ep.run_decompositions(get_decomp_table())
    return (TorchConverter(mode=TorchConverter.Mode.RELEASE)
            .add_exported_program(ep, input_names=input_names, output_names=output_names)
            .to_coreai())


def export_models(variants) -> None:
    seg_in = (torch.randn(1, 1, SEG_SAMPLES) * 0.1,)
    emb_in = (torch.randn(1, FBANK_FRAMES, N_MELS) + 10.0, (torch.rand(1, N_LOCAL_SPK, SEG_FRAMES) > 0.5).float())

    for mode, stem in [("unrolled", "pyannote_segmentation"), ("loop", "pyannote_segmentation_loop")]:
        path = PDIR / f"{stem}_fp16.aimodel"
        if path.exists():
            print(f"skip {path.name} (exists)")
            continue
        t0 = time.time()
        seg, _, _ = load_pyannote_models()
        m = SegmentationCore(seg, mode).eval().half()
        prog = convert(m, seg_in, ["audio"], ["log_probs"])
        prog.save_asset(path, meta(
            f"pyannote community-1 powerset segmentation (PyanNet: SincNet + 4x BiLSTM-128 + 2x Linear), "
            f"fp16, LSTM {mode}. Input `audio` float32 [1,1,160000] = 10 s mono 16 kHz in [-1,1]. "
            f"Output `log_probs` float16 [1,589,7] = log-softmax over 7 powerset classes "
            f"(see pipeline.json: {{}}, {{0}}, {{1}}, {{2}}, {{0,1}}, {{0,2}}, {{1,2}})."))
        print(f"[{path.name}] {time.time() - t0:.0f}s")

    for variant in variants:
        path = PDIR / f"pyannote_embedding_{variant}.aimodel"
        if path.exists():
            print(f"skip {path.name} (exists)")
            continue
        t0 = time.time()
        _, emb, _ = load_pyannote_models()
        m = EmbeddingCore(emb).eval().half()
        if variant == "int8":
            m = int8(m, emb_in)
        prog = convert(m, emb_in, ["fbank", "masks"], ["embeddings"])
        prog.save_asset(path, meta(
            f"pyannote community-1 speaker embedding (WeSpeaker ResNet34-LM, 256-d), {variant}. "
            f"Inputs: `fbank` float32 [1,998,80] raw Kaldi log-mel fbank of a 10 s chunk (no mean "
            f"normalization; CMN is done in-graph), `masks` float32 [1,3,589] per-local-speaker "
            f"frame weights at segmentation frame rate. Output `embeddings` float16 [1,3,256] "
            f"(unnormalized x-vectors, one per mask row)."))
        print(f"[{path.name}] {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ front-end / PLDA ----

def kaldi_mel_banks(num_bins=80, n_fft=512, sr=16000, low=20.0, high=0.0) -> np.ndarray:
    """Kaldi/torchaudio mel filterbank [num_bins, n_fft//2 + 1] (last FFT bin zero-padded)."""
    import torchaudio.compliance.kaldi as k

    bins, _ = k.get_mel_banks(num_bins, n_fft, float(sr), low, high, 100.0, -500.0, 1.0)
    return torch.nn.functional.pad(bins, (0, 1)).numpy().astype(np.float32)


def kaldi_window(n=400) -> np.ndarray:
    return (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))).astype(np.float32)


def export_frontend_and_plda(snap) -> dict:
    kaldi_mel_banks().astype("<f4").tofile(PDIR / "fbank_mel_filters.f32")
    kaldi_window().astype("<f4").tofile(PDIR / "fbank_window.f32")

    from scipy.linalg import eigh

    x = np.load(snap / "plda" / "xvec_transform.npz")
    p = np.load(snap / "plda" / "plda.npz")
    mean1, mean2, lda = x["mean1"], x["mean2"], x["lda"]
    mu, tr, psi = p["mu"], p["tr"], p["psi"]
    # identical to pyannote.audio.utils.vbx.vbx_setup; we store the *resolved* eigen-basis so
    # Swift never needs a generalized eigensolver (and eigenvector signs are pinned).
    W = np.linalg.inv(tr.T.dot(tr))
    B = np.linalg.inv((tr.T / psi).dot(tr))
    acvar, wccn = eigh(B, W)
    plda_psi = acvar[::-1].copy()
    plda_tr = wccn.T[::-1].copy()
    lda_dim = 128
    np.savez(PDIR / "plda.npz", mean1=mean1.astype(np.float64), mean2=mean2.astype(np.float64),
             lda=lda.astype(np.float64), plda_mu=mu.astype(np.float64),
             plda_tr=plda_tr[:lda_dim].astype(np.float64), plda_psi=plda_psi[:lda_dim].astype(np.float64))
    for name, arr in [("mean1", mean1), ("mean2", mean2), ("lda", lda), ("plda_mu", mu),
                      ("plda_tr", plda_tr[:lda_dim]), ("plda_psi", plda_psi[:lda_dim])]:
        np.ascontiguousarray(arr, dtype="<f8").tofile(PDIR / f"plda_{name.removeprefix('plda_')}.f64")
    desc = {
        "source": SOURCE + " (plda/xvec_transform.npz, plda/plda.npz; PLDA by BUT Speech@FIT)",
        "license": LICENSE,
        "files": {
            "plda.npz": "all arrays below, float64",
            "plda_<name>.f64": "same arrays as raw little-endian float64, row-major",
        },
        "arrays": {
            "mean1": {"shape": list(mean1.shape), "desc": "x-vector mean (256)"},
            "lda": {"shape": list(lda.shape), "desc": "LDA matrix [256, 128]"},
            "mean2": {"shape": list(mean2.shape), "desc": "post-LDA mean (128)"},
            "mu": {"shape": list(mu.shape), "desc": "PLDA mean (128), file plda_mu.f64"},
            "tr": {"shape": [lda_dim, lda.shape[1]], "desc": "PLDA transform rows (already "
                   "eigen-resolved and sorted by decreasing between-class variance), file plda_tr.f64"},
            "psi": {"shape": [lda_dim], "desc": "PLDA between-class variances Phi (decreasing), "
                    "file plda_psi.f64"},
        },
        "xvec_transform": "x1 = sqrt(256) * l2norm(x - mean1)  ->  x2 = x1 @ lda  ->  "
                          "x3 = sqrt(128) * l2norm(x2 - mean2)   (l2norm along feature axis)",
        "plda_transform": "fea = (x3 - mu) @ tr.T   -> [N, 128];  Phi = psi",
        "note": "pyannote computes tr/psi with scipy.linalg.eigh(B, W) at load time; "
                "these files store the result so it is reproducible bit-for-bit.",
    }
    (PDIR / "plda.json").write_text(json.dumps(desc, indent=2) + "\n")
    return desc


def min_num_samples(emb) -> int:
    """Same binary search as PyannoteAudioPretrainedSpeakerEmbedding.min_num_samples."""
    lower, upper = 2, 8000
    middle = (lower + upper) // 2
    with torch.inference_mode():
        while lower + 1 < upper:
            try:
                emb(torch.randn(1, 1, middle))
                upper = middle
            except Exception:
                lower = middle
            middle = (lower + upper) // 2
    return upper


def write_pipeline_json(seg, emb, snap) -> None:
    import yaml

    cfg = yaml.safe_load((snap / "config.yaml").read_text())
    rf = seg.receptive_field
    mns = min_num_samples(emb)
    min_num_frames = int(np.ceil(SEG_FRAMES * mns / SEG_SAMPLES))
    from itertools import combinations
    powerset = [list(c) for k in range(3) for c in combinations(range(3), k)]
    spec = {
        "name": "pyannote/speaker-diarization-community-1 (pyannote.audio 4.0.x SpeakerDiarization)",
        "source": SOURCE,
        "license": LICENSE,
        "original_config": cfg,
        "sample_rate": 16000,
        "audio": "mono float32 in [-1, 1] (int16 / 32768); downmix by averaging channels",
        "models": {
            "segmentation": {
                "files": ["pyannote_segmentation_fp16.aimodel (CPU; LSTM unrolled)",
                          "pyannote_segmentation_loop_fp16.aimodel (GPU; LSTM while_loop)"],
                "function": "main",
                "input": {"audio": [1, 1, SEG_SAMPLES], "dtype": "float32"},
                "output": {"log_probs": [1, SEG_FRAMES, N_POWERSET], "dtype": "float16"},
                "frames": {"start": rf.start, "duration": rf.duration, "step": rf.step,
                           "note": "frame i of a chunk starting at t0 covers "
                                   "[t0 + start + i*step, + duration]; center = t0 + i*step + duration/2"},
            },
            "embedding": {
                "files": ["pyannote_embedding_fp16.aimodel", "pyannote_embedding_int8.aimodel"],
                "function": "main",
                "inputs": {"fbank": [1, FBANK_FRAMES, N_MELS], "masks": [1, N_LOCAL_SPK, SEG_FRAMES],
                           "dtype": "float32"},
                "output": {"embeddings": [1, N_LOCAL_SPK, EMB_DIM], "dtype": "float16"},
                "in_graph": "CMN (subtract per-chunk mean over the 998 frames), ResNet34, "
                            "nearest-neighbour resampling of masks 589 -> 125 frames "
                            "(src = floor(dst*589/125)), weighted mean + unbiased weighted std "
                            "pooling (StatsPool), Linear 5120 -> 256",
            },
        },
        "fbank_frontend": {
            "reference": "torchaudio.compliance.kaldi.fbank as called by pyannote WeSpeakerResNet34",
            "input_scale": "waveform * 32768 (i.e. int16 scale)",
            "num_mel_bins": 80,
            "frame_length_ms": 25, "frame_shift_ms": 10, "window_size": 400, "window_shift": 160,
            "snip_edges": True,
            "num_frames": "1 + (num_samples - 400) // 160  (998 for a 160000-sample chunk)",
            "dither": 0.0,
            "remove_dc_offset": True,
            "preemphasis_coefficient": 0.97,
            "preemphasis": "per frame, after DC removal: y[0] = x[0] - 0.97*x[0]; y[i] = x[i] - 0.97*x[i-1]",
            "window": "hamming (Kaldi): 0.54 - 0.46*cos(2*pi*n/(400-1)), n=0..399; fbank_window.f32",
            "round_to_power_of_two": True, "n_fft": 512,
            "spectrum": "power = |rfft(frame zero-padded to 512)|^2  (257 bins)",
            "mel": "Kaldi mel banks, low_freq 20 Hz, high_freq 8000 Hz (Nyquist), mel(f)=1127*ln(1+f/700); "
                   "fbank_mel_filters.f32 = float32 [80, 257] row-major (last column zero)",
            "log": "log(max(mel_energy, 1.1920928955078125e-07))  (float32 epsilon)",
            "use_energy": False, "use_log_fbank": True, "use_power": True,
            "cmn": "per 10 s chunk, subtract mean over frames -- done INSIDE the embedding model",
        },
        "segmentation_stage": {
            "window_duration_s": 10.0, "window_samples": SEG_SAMPLES,
            "step_s": 1.0, "step_samples": 16000,
            "chunks": "chunk k starts at sample k*16000 for k = 0..floor((N-160000)/16000); "
                      "if N < 160000 or (N-160000) % 16000 > 0 add ONE last chunk starting at "
                      "num_full_chunks*16000, zero-padded on the right to 160000 samples",
            "powerset_classes": powerset,
            "powerset_to_multilabel": "hard: one-hot(argmax over 7 log_probs) @ mapping[7,3] "
                                      "-> binary [589, 3] per chunk (no threshold, no soft)",
            "binarization": "powerset model => argmax only; segmentation.threshold unused",
        },
        "speaker_count": {
            "def": "per chunk, sum the binary activations over the 3 local speakers -> [chunks, 589]; "
                   "overlap-add onto the global frame grid (see aggregation) WITHOUT hamming, warm_up "
                   "(0,0), averaged by the number of contributing chunks; round to nearest int "
                   "(numpy rint: half to even) -> count[global_frame] (uint8)",
            "cap": "after clustering: count = min(count, max_speakers) (max_speakers=inf by default)",
        },
        "aggregation": {
            "global_frames": "SlidingWindow(start=0, duration=rf.duration, step=rf.step)",
            "chunk_start_frame": "closest_frame(chunk_start + 0.5*rf.duration) = "
                                 "int(round((chunk_start + 0.5*duration - 0.5*duration) / step)) "
                                 "= round(chunk_start / step)",
            "num_global_frames": "closest_frame(last_chunk_start + 10.0 + 0.5*rf.duration) + 1",
            "note": "frames covered by no chunk get value 0 (missing=0)",
        },
        "embedding_stage": {
            "per": "every (chunk, local speaker) pair -> chunks*3 embeddings",
            "audio": "the same 10 s chunk audio (zero-padded last chunk)",
            "embedding_exclude_overlap": cfg["pipeline"]["params"]["embedding_exclude_overlap"],
            "mask_rule": "clean_mask = mask * (sum over speakers of mask < 2); use clean_mask if "
                         f"sum(clean_mask) > min_num_frames ({min_num_frames}) else the full mask",
            "min_num_samples": mns, "min_num_frames": min_num_frames,
        },
        "clustering": {
            "algorithm": "VBxClustering (AHC init + VBx), then constrained assignment",
            "params": cfg["params"]["clustering"] | {"maxIters": 20, "init_smoothing": 7.0,
                                                     "epsilon": 1e-4, "lda_dimension": 128},
            "filter_embeddings": "train set = (chunk,spk) with no NaN and num_clean_frames >= "
                                 "0.2*589 where clean frames = frames with exactly ONE active local "
                                 "speaker in that chunk (num_clean_frames = sum(mask * (sum_spk==1)))",
            "if_lt_2_train": "all hard_clusters = 0, single speaker",
            "ahc": "x / ||x|| ; scipy linkage(method='centroid', metric='euclidean'); "
                   "fcluster(criterion='distance', t=threshold) (a merged cluster is flat iff the max "
                   "merge height in its subtree <= t); relabel to 0..K-1 (np.unique inverse)",
            "vbx": "fea = PLDA transform of raw train embeddings (plda.json); "
                   "qinit = softmax(7.0 * onehot(ahc)) rows; VBx(X=fea, Phi=psi, Fa, Fb, "
                   "pi=K uniform, gamma=qinit, maxIters=20, epsilon=1e-4) -- see "
                   "reference_pipeline.py:vbx",
            "centroids": "keep speakers with pi > 1e-7: W = gamma[:, kept]; centroids = W.T @ "
                         "train_embeddings / W.sum(0)[:, None]  (raw 256-d embeddings)",
            "num_speakers_constraints": "if num/min/max speakers given and K differs -> KMeans "
                                        "(n_init=3, random_state=42) on l2-normalized train embeddings "
                                        "and unconstrained argmax (not implemented in reference)",
            "assignment": "soft = 2 - cosine_distance(all embeddings, centroids) [chunks,3,K]; "
                          "soft[inactive (chunk,spk)] = min(soft) - 1; per chunk Hungarian "
                          "(maximize) -> hard_clusters [chunks, 3] (unassigned -> -2); "
                          "finally hard_clusters[spk never active in chunk] = -2",
        },
        "reconstruction": {
            "clustered_segmentation": "for each chunk and cluster k: max over local speakers "
                                      "assigned to k of the binary activations; clusters absent "
                                      "from the chunk = NaN (do not contribute)",
            "activations": "overlap-add clustered segmentations onto the global grid, SUM "
                           "(skip_average=True), NaN-masked",
            "discrete": "for each global frame t, mark the count[t] clusters with the highest "
                        "activation as active (argsort descending; stable tie order as numpy "
                        "argsort(-x) default quicksort)",
            "exclusive": "same with count = min(count, 1)",
        },
        "to_annotation": {
            "binarize": "onset = offset = 0.5 on the discrete [frames, K] matrix, frame timestamp = "
                        "frame center (start + i*step + duration/2)",
            "min_duration_on": 0.0,
            "min_duration_off": cfg["params"]["segmentation"]["min_duration_off"],
            "segments": "an active run from frame i to j (exclusive) -> [center(i), center(j)] "
                        "(pyannote Binarize: start at first active frame center, end at first "
                        "inactive frame center; ends at last frame center if still active)",
            "labels": "SPEAKER_00.. in order of the sorted cluster index",
        },
    }
    (PDIR / "pipeline.json").write_text(json.dumps(spec, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["fp16", "int8"])
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args()
    PDIR.mkdir(parents=True, exist_ok=True)
    seg, emb, snap = load_pyannote_models()
    export_frontend_and_plda(snap)
    write_pipeline_json(seg, emb, snap)
    if not args.skip_models:
        export_models(args.variants)


if __name__ == "__main__":
    main()
