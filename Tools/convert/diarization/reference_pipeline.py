"""Reference community-1 diarization pipeline built ONLY from the exported Core AI models
(out/pyannote/*.aimodel) + numpy (fbank front-end, aggregation, AHC, VBx, assignment).
This is the blueprint for the Swift port; every step mirrors out/pyannote/pipeline.json.

    uv run reference_pipeline.py --name tts_4spk [--seg pyannote_segmentation_fp16]
        [--emb pyannote_embedding_fp16] [--unit cpu|gpu|ane|default] [--seg-unit ...]

Writes out/pyannote/rttm/<name>.<tag>.rttm and prints '@@RESULT {json}' (timings, and
step-by-step agreement with the original pipeline's cached intermediates if present).
Meant to be run in a subprocess (see evaluate_pyannote.py) because Core AI can abort.
"""

import argparse
import json
import time
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from common import CACHE, OUT, load_wav, write_rttm
from coreai_rt import CoreAIFunction, emit

PDIR = OUT / "pyannote"
SR = 16000
WIN = 160000
STEP = 16000
N_SPK = 3


# ------------------------------------------------------------------------ config ----

class Spec:
    def __init__(self):
        p = json.loads((PDIR / "pipeline.json").read_text())
        fr = p["models"]["segmentation"]["frames"]
        self.frame_start, self.frame_dur, self.frame_step = fr["start"], fr["duration"], fr["step"]
        self.powerset = np.zeros((7, N_SPK), dtype=np.float32)
        for k, members in enumerate(p["segmentation_stage"]["powerset_classes"]):
            self.powerset[k, members] = 1.0
        self.min_num_frames = p["embedding_stage"]["min_num_frames"]
        self.exclude_overlap = p["embedding_stage"]["embedding_exclude_overlap"]
        c = p["clustering"]["params"]
        self.threshold, self.Fa, self.Fb = c["threshold"], c["Fa"], c["Fb"]
        self.max_iters, self.init_smoothing, self.lda_dim = c["maxIters"], c["init_smoothing"], c["lda_dimension"]
        self.window = np.fromfile(PDIR / "fbank_window.f32", dtype="<f4")
        self.mel = np.fromfile(PDIR / "fbank_mel_filters.f32", dtype="<f4").reshape(80, 257)
        z = np.load(PDIR / "plda.npz")
        self.plda = {k: z[k] for k in z.files}


# ---------------------------------------------------------------------- front-end ----

def kaldi_fbank(chunk: np.ndarray, spec: Spec) -> np.ndarray:
    """torchaudio.compliance.kaldi.fbank(chunk*32768, 80 bins, 25/10 ms, hamming, dither 0,
    snip_edges, no energy) re-implemented in numpy. chunk: [160000] -> [998, 80] float32."""
    x = chunk.astype(np.float64) * 32768.0
    n = 1 + (len(x) - 400) // 160
    idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)  # remove DC offset
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * prev  # pre-emphasis (first sample uses itself)
    frames = frames * spec.window
    power = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2  # [n, 257]
    mel = power @ spec.mel.T.astype(np.float64)
    return np.log(np.maximum(mel, 1.1920928955078125e-07)).astype(np.float32)


# ------------------------------------------------------------------------ helpers ----

def chunk_starts(num_samples: int) -> tuple[list[int], bool]:
    n_full = (num_samples - WIN) // STEP + 1 if num_samples >= WIN else 0
    starts = [k * STEP for k in range(n_full)]
    has_last = num_samples < WIN or (num_samples - WIN) % STEP > 0
    if has_last:
        starts.append(n_full * STEP)
    return starts, has_last


def get_chunk(audio: np.ndarray, start: int) -> np.ndarray:
    c = audio[start: start + WIN]
    return np.pad(c, (0, WIN - len(c))) if len(c) < WIN else c


def aggregate(scores: np.ndarray, starts_s: np.ndarray, spec: Spec, skip_average: bool) -> np.ndarray:
    """pyannote Inference.aggregate (hamming=False, warm_up=0, missing=0). scores: [C, F, K]
    with NaN = 'does not contribute'. Returns [num_frames, K]."""
    C, F, K = scores.shape
    step, dur = spec.frame_step, spec.frame_dur
    closest = lambda t: int(np.rint((t - 0.5 * dur) / step))  # SlidingWindow(start=0).closest_frame
    num_frames = closest(starts_s[-1] + 10.0 + 0.5 * dur) + 1
    out = np.zeros((num_frames, K), dtype=np.float32)
    cnt = np.zeros((num_frames, K), dtype=np.float32)
    seen = np.zeros((num_frames, K), dtype=np.float32)
    for c in range(C):
        s = scores[c]
        mask = 1.0 - np.isnan(s)
        s = np.nan_to_num(s, nan=0.0)
        f0 = closest(starts_s[c] + 0.5 * dur)
        out[f0: f0 + F] += s * mask
        cnt[f0: f0 + F] += mask
        seen[f0: f0 + F] = np.maximum(seen[f0: f0 + F], mask)
    avg = out if skip_average else out / np.maximum(cnt, 1e-12)
    avg[seen == 0.0] = 0.0
    return avg


# --------------------------------------------------------------------- clustering ----

def l2n(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def centroid_linkage_fcluster(X: np.ndarray, t: float) -> np.ndarray:
    """scipy linkage(X, 'centroid') + fcluster(t, 'distance') in numpy.
    Lance-Williams centroid update on squared Euclidean distances; a merge is kept iff the
    maximum merge height in its subtree <= t. Returns labels 0..K-1 (order of first index)."""
    n = len(X)
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    alive = np.ones(n, dtype=bool)
    node_max = np.zeros(n)  # max merge height inside the cluster represented by row i
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    member = np.arange(n)  # representative observation of each active row
    for _ in range(n - 1):
        flat = np.argmin(D)
        i, j = divmod(flat, n)
        h = np.sqrt(max(D[i, j], 0.0))
        hmax = max(h, node_max[i], node_max[j])
        if hmax <= t:
            parent[find(member[j])] = find(member[i])
        ni, nj = size[i], size[j]
        new = (ni * D[i] + nj * D[j]) / (ni + nj) - ni * nj * D[i, j] / (ni + nj) ** 2
        new[~alive] = np.inf
        D[i, :] = new
        D[:, i] = new
        D[i, i] = np.inf
        D[j, :] = np.inf
        D[:, j] = np.inf
        alive[j] = False
        size[i] = ni + nj
        node_max[i] = hmax
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def vbx(X, Phi, Fa, Fb, gamma, max_iters, epsilon=1e-4):
    """pyannote.audio.utils.vbx.VBx (GMM variant, no HMM)."""
    D = X.shape[1]
    pi = np.ones(gamma.shape[1]) / gamma.shape[1]
    G = -0.5 * (np.sum(X ** 2, axis=1, keepdims=True) + D * np.log(2 * np.pi))
    V = np.sqrt(Phi)
    rho = X * V
    elbo_prev = None
    for ii in range(max_iters):
        invL = 1.0 / (1 + Fa / Fb * gamma.sum(axis=0, keepdims=True).T * Phi)
        alpha = Fa / Fb * invL * gamma.T.dot(rho)
        log_p = Fa * (rho.dot(alpha.T) - 0.5 * (invL + alpha ** 2).dot(Phi) + G)
        lpi = np.log(pi + 1e-8)
        log_px = logsumexp(log_p + lpi, axis=-1)
        gamma = np.exp(log_p + lpi - log_px[:, None])
        pi = gamma.sum(axis=0)
        pi = pi / pi.sum()
        elbo = log_px.sum() + Fb * 0.5 * np.sum(np.log(invL) - invL - alpha ** 2 + 1)
        if ii > 0 and elbo - elbo_prev < epsilon:
            break
        elbo_prev = elbo
    return gamma, pi


def plda_transform(x: np.ndarray, p: dict, lda_dim: int) -> np.ndarray:
    x1 = np.sqrt(p["lda"].shape[0]) * l2n(x - p["mean1"])
    x2 = x1 @ p["lda"]
    x3 = np.sqrt(p["lda"].shape[1]) * l2n(x2 - p["mean2"])
    return ((x3 - p["plda_mu"]) @ p["plda_tr"].T)[:, :lda_dim]


def best_assignment(score: np.ndarray) -> list[tuple[int, int]]:
    """Max-weight matching of rows (local speakers) to columns (clusters), = scipy
    linear_sum_assignment(maximize=True) for these tiny matrices (brute force)."""
    R, K = score.shape
    best, best_pairs = -np.inf, []
    if K >= R:
        for cols in permutations(range(K), R):
            s = sum(score[r, c] for r, c in enumerate(cols))
            if s > best:
                best, best_pairs = s, list(enumerate(cols))
    else:
        for rows in permutations(range(R), K):
            s = sum(score[r, c] for c, r in enumerate(rows))
            if s > best:
                best, best_pairs = s, sorted((r, c) for c, r in enumerate(rows))
    return best_pairs


def cluster(embeddings: np.ndarray, binary: np.ndarray, spec: Spec):
    """VBxClustering.__call__ with no speaker-count constraints. embeddings [C,3,256],
    binary [C,589,3]. Returns hard_clusters [C,3] (int, -2 = none)."""
    C, F, S = binary.shape
    single = binary.sum(axis=2, keepdims=True) == 1
    num_clean = (binary * single).sum(axis=1)  # [C, 3]
    active = num_clean >= 0.2 * F
    valid = ~np.any(np.isnan(embeddings), axis=2)
    ci, si = np.where(active & valid)
    train = embeddings[ci, si].astype(np.float64)
    if len(train) < 2:
        return np.zeros((C, S), dtype=np.int64), 1
    ahc = centroid_linkage_fcluster(l2n(train), spec.threshold)
    fea = plda_transform(train, spec.plda, spec.lda_dim)
    q = np.zeros((len(ahc), ahc.max() + 1))
    q[np.arange(len(ahc)), ahc] = 1.0
    q = np.exp(q * spec.init_smoothing)
    q /= q.sum(axis=1, keepdims=True)
    gamma, pi = vbx(fea, spec.plda["plda_psi"][: spec.lda_dim], spec.Fa, spec.Fb, q, spec.max_iters)
    W = gamma[:, pi > 1e-7]
    centroids = W.T @ train / W.sum(0, keepdims=True).T
    e = embeddings.reshape(-1, embeddings.shape[-1]).astype(np.float64)
    cos = l2n(e) @ l2n(centroids).T  # cosine similarity; soft = 2 - (1 - cos) = 1 + cos
    soft = (1.0 + cos).reshape(C, S, -1)
    soft[binary.sum(axis=1) == 0] = np.nanmin(soft) - 1.0
    soft = np.nan_to_num(soft, nan=np.nanmin(soft))
    hard = -2 * np.ones((C, S), dtype=np.int64)
    for c in range(C):
        for s, k in best_assignment(soft[c]):
            hard[c, s] = k
    return hard, centroids.shape[0]


# ------------------------------------------------------------------ reconstruction ----

def reconstruct(binary, hard, count, starts_s, spec: Spec) -> np.ndarray:
    C, F, S = binary.shape
    K = int(hard.max()) + 1
    clustered = np.full((C, F, K), np.nan, dtype=np.float32)
    for c in range(C):
        for k in np.unique(hard[c]):
            if k == -2:
                continue
            clustered[c, :, k] = binary[c][:, hard[c] == k].max(axis=1)
    act = aggregate(clustered, starts_s, spec, skip_average=True)
    if act.shape[1] < count.max():
        act = np.pad(act, ((0, 0), (0, int(count.max()) - act.shape[1])))
    n = min(len(act), len(count))
    act, count = act[:n], count[:n]
    order = np.argsort(-act, axis=-1)
    out = np.zeros_like(act)
    for t in range(n):
        out[t, order[t, : count[t]]] = 1.0
    return out


def binarize(discrete: np.ndarray, spec: Spec):
    """pyannote Binarize(onset=offset=0.5, min_duration_on/off=0) on frame centers."""
    ts = spec.frame_start + np.arange(len(discrete)) * spec.frame_step + spec.frame_dur / 2
    segs = []
    for k in range(discrete.shape[1]):
        y = discrete[:, k]
        start, on = ts[0], y[0] > 0.5
        for t, v in zip(ts[1:], y[1:]):
            if on and v < 0.5:
                segs.append((start, t, k))
                on = False
            elif not on and v > 0.5:
                start, on = t, True
        if on:
            segs.append((start, ts[-1], k))
    return segs


# ------------------------------------------------------------------------- driver ----

def diarize(audio: np.ndarray, seg_fn: CoreAIFunction, emb_fn: CoreAIFunction, spec: Spec, stats: dict):
    starts, _ = chunk_starts(len(audio))
    starts_s = np.array(starts) / SR
    C = len(starts)
    binary = np.zeros((C, 589, N_SPK), dtype=np.float32)
    logp_all = np.zeros((C, 589, 7), dtype=np.float32)
    t_seg = []
    for c, s in enumerate(starts):
        x = get_chunk(audio, s)[None, None]
        t0 = time.perf_counter()
        logp = seg_fn(audio=x)["log_probs"][0]
        t_seg.append(time.perf_counter() - t0)
        logp_all[c] = logp
        binary[c] = spec.powerset[logp.argmax(-1)]
    # speaker count
    count = aggregate(binary.sum(-1, keepdims=True), starts_s, spec, skip_average=False)
    count = np.rint(count[:, 0]).astype(np.int64)
    # embeddings (one call per chunk = 3 local speakers)
    emb = np.zeros((C, N_SPK, 256), dtype=np.float32)
    t_emb, t_fbank = [], []
    clean = binary * (binary.sum(-1, keepdims=True) < 2)
    for c, s in enumerate(starts):
        masks = np.zeros((N_SPK, 589), dtype=np.float32)
        for k in range(N_SPK):
            use_clean = spec.exclude_overlap and clean[c, :, k].sum() > spec.min_num_frames
            masks[k] = clean[c, :, k] if use_clean else binary[c, :, k]
        t0 = time.perf_counter()
        fb = kaldi_fbank(get_chunk(audio, s), spec)
        t1 = time.perf_counter()
        emb[c] = emb_fn(fbank=fb[None], masks=masks[None])["embeddings"][0]
        t_fbank.append(t1 - t0)
        t_emb.append(time.perf_counter() - t1)
    t0 = time.perf_counter()
    hard, n_clusters = cluster(emb, binary, spec)
    hard[binary.sum(axis=1) == 0] = -2
    discrete = reconstruct(binary, hard, count, starts_s, spec)
    segs = binarize(discrete, spec)
    stats.update(seg_ms=[t * 1e3 for t in t_seg], emb_ms=[t * 1e3 for t in t_emb],
                 fbank_ms=[t * 1e3 for t in t_fbank], cluster_s=time.perf_counter() - t0,
                 num_chunks=C, num_clusters=int(n_clusters))
    return segs, {"binary": binary, "emb": emb, "logp": logp_all}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seg", default="pyannote_segmentation_fp16")
    ap.add_argument("--emb", default="pyannote_embedding_fp16")
    ap.add_argument("--unit", default="cpu")
    ap.add_argument("--seg-unit", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    seg_unit = args.seg_unit or args.unit
    tag = args.tag or f"coreai.{args.seg}.{args.emb}.{seg_unit}-{args.unit}"

    spec = Spec()
    seg_fn = CoreAIFunction(PDIR / f"{args.seg}.aimodel", seg_unit)
    emb_fn = CoreAIFunction(PDIR / f"{args.emb}.aimodel", args.unit)
    audio = load_wav(args.name)
    stats = {}
    t0 = time.perf_counter()
    segs, inter = diarize(audio, seg_fn, emb_fn, spec, stats)
    wall = time.perf_counter() - t0
    write_rttm(PDIR / "rttm" / f"{args.name}.{tag}.rttm", args.name,
               [(s, e, f"SPEAKER_{k:02d}") for s, e, k in segs])
    dur = len(audio) / SR
    res = {"name": args.name, "tag": tag, "seg_load_s": seg_fn.load_s, "emb_load_s": emb_fn.load_s,
           "wall_s": wall, "audio_s": dur, "rtfx": dur / wall,
           "num_chunks": stats["num_chunks"], "num_clusters": stats["num_clusters"],
           "cluster_s": stats["cluster_s"]}
    for k in ("seg_ms", "emb_ms", "fbank_ms"):
        v = np.array(stats[k][1:] or stats[k])  # drop first (warm-up) call
        res[k] = {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "n": len(v)}
    ref = CACHE / "pyannote_ref" / f"{args.name}.npz"
    if ref.exists():  # step-by-step agreement with the original torch pipeline
        z = np.load(ref)
        b = z["segmentation"]
        if b.shape == inter["binary"].shape:
            res["seg_frame_agreement"] = float((b == inter["binary"]).all(-1).mean())
        e0, e1 = z["embeddings"], inter["emb"]
        act = inter["binary"].sum(1) > 0
        if e0.shape == e1.shape and act.any():
            cs = (l2n(e0[act]) * l2n(e1[act])).sum(-1)
            res["emb_cosine"] = {"min": float(cs.min()), "mean": float(cs.mean())}
    emit(res)


if __name__ == "__main__":
    main()
