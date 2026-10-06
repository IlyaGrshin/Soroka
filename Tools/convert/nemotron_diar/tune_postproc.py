"""Grid search of the post-processing (postproc.py) on saved probabilities, leave-one-video-out cross-validation.

    .venv/bin/python tune_postproc.py <run dir> --set ytru --mode overlap|exclusive|live [--top 15]
Fast frame-level DER (10 ms, collar 0.25 = ±0.125 s around reference boundaries, overlap scored, optimal 1:1
mapping) — same definition as pyannote.metrics (der.py); check the chosen settings with postproc.py + der.py.
Folds = source videos (ids `<video>_<n>`); for each fold the best setting on the other videos is scored on it.
"""

from __future__ import annotations

import argparse
import ast
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import manifest
from postproc import FRAME, Post, exclusive_turns, live_turns, load_probs, turns


def reference(it, n):
    segs = [l.split() for l in it["rttm_path"].read_text().splitlines() if l.startswith("SPEAKER")]
    labels = sorted({s[7] for s in segs})
    ref = np.zeros((n, len(labels)), dtype=np.int8)  # counts: overlapping same-speaker reference segments count twice (as in pyannote)
    scored = np.ones(n, dtype=bool)
    c = int(round(0.125 / FRAME))
    for s in segs:
        a, b = float(s[3]), float(s[3]) + float(s[4])
        i, j = int(round(a / FRAME)), int(round(b / FRAME))
        ref[i:j, labels.index(s[7])] += 1
        for t in (i, j):
            scored[max(0, t - c):max(0, t + c)] = False
    return ref, scored


def hyp_matrix(t, n):
    spk = sorted({s for _, _, s in t})
    h = np.zeros((n, max(1, len(spk))), dtype=bool)
    for a, b, s in t:
        h[int(round(a / FRAME)):int(round(b / FRAME)), spk.index(s)] = True
    return h


def der_counts(ref, scored, hyp):
    r, h = ref[scored], hyp[: len(ref)][scored]
    if len(h) < len(r):
        h = np.vstack([h, np.zeros((len(r) - len(h), h.shape[1]), dtype=bool)])
    nr, nh = r.sum(1), h.sum(1)
    co = (r > 0).T.astype(np.int32) @ h.astype(np.int32)
    i, j = linear_sum_assignment(-co)
    correct = co[i, j].sum()
    return np.array([nr.sum(), np.maximum(0, nr - nh).sum(), np.maximum(0, nh - nr).sum(),
                     np.minimum(nr, nh).sum() - correct], dtype=float)


def change_stats(t, audio_s):
    """Hypothesis speaker changes per minute (score_live_diar.py: same-speaker gaps < 0.05 s merged)."""
    seq = []
    for a, b, s in sorted(t):
        if seq and seq[-1][2] == s and a - seq[-1][1] < 0.05:
            seq[-1][1] = max(seq[-1][1], b)
        else:
            seq.append([a, b, s])
    return sum(1 for x, y in zip(seq, seq[1:]) if x[2] != y[2]) / (audio_s / 60)


DATA = {}


def load(run, set_name):
    for it in manifest(set_name):
        p = load_probs(Path(run), it["id"])
        if p is None:
            continue
        ref, scored = reference(it, len(p))
        DATA[it["id"]] = (p, ref, scored)


def evaluate(args):
    mode, params = args
    res = {}
    for uid, (p, ref, scored) in DATA.items():
        if mode == "live":
            t, lat = live_turns(p, **params)
            extra = float(np.mean(lat)) if len(lat) else 0.0
        else:
            post = Post(**params)
            t = exclusive_turns(p, post) if mode == "exclusive" else turns(p, post=post)
            extra = 0.0
        res[uid] = (der_counts(ref, scored, hyp_matrix(t, len(p))), change_stats(t, len(p) * FRAME), extra)
    return params, res


def grid(mode, kind="full"):
    if mode == "live":
        for th, off, hold, fill in itertools.product([0.4, 0.5], [None, 0.3], [0, 0.1, 0.25, 0.5, 0.75, 1.0],
                                                     [0, 0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5]):
            if (off is not None and off >= th) or (hold and fill):
                continue
            yield dict(threshold=th, offset=off, hold=hold, fill=fill)
        return
    if kind == "bridge":
        for br in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
            yield dict(onset=0.5, bridge=br)
        return
    for on, off, pon, poff, mon, br in itertools.product(
            [0.4, 0.5, 0.6, 0.7], [None, 0.2, 0.3, 0.4], [0, 0.1], [0, 0.1, 0.2],
            [0, 0.2], [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]):
        if off is not None and off >= on:
            continue
        yield dict(onset=on, offset=off, pad_on=pon, pad_off=poff, min_on=mon, bridge=br)


def total(res, ids):
    c = sum(res[i][0] for i in ids)
    return 100 * (c[1] + c[2] + c[3]) / c[0], 100 * c[1:] / c[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--set", default="ytru")
    ap.add_argument("--mode", choices=["overlap", "exclusive", "live"], required=True)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--base", default=None, help="baseline params as python dict literal")
    ap.add_argument("--grid", choices=["full", "bridge"], default="full")
    ap.add_argument("--constrain", action="store_true",
                    help="only settings whose confusion and flips/min (on the selection files) are not above the baseline")
    a = ap.parse_args()
    load(a.run, a.set)
    ids = sorted(DATA)
    folds = defaultdict(list)
    for i in ids:
        folds[i.rsplit("_", 1)[0]].append(i)
    combos = list(grid(a.mode, a.grid))
    with ProcessPoolExecutor(8, initializer=load, initargs=(a.run, a.set)) as ex:
        results = list(ex.map(evaluate, [(a.mode, c) for c in combos], chunksize=4))

    def row(params, res, sel=ids):
        der, (miss, fa, conf) = total(res, sel)
        flips = np.mean([res[i][1] for i in sel])
        lat = np.mean([res[i][2] for i in sel])
        return f"DER {der:5.2f}  miss {miss:4.1f} FA {fa:4.1f} conf {conf:4.1f}  flips/min {flips:5.1f}  +lat {lat:.2f}  {params}"

    base = ast.literal_eval(a.base) if a.base else (dict(threshold=0.5) if a.mode == "live" else dict(onset=0.5, bridge=0.5))
    base_res = evaluate((a.mode, base))[1]
    print("baseline  ", row(base, base_res))
    def ok(res, sel):
        if not a.constrain:
            return True
        conf, base_conf = total(res, sel)[1][2], total(base_res, sel)[1][2]
        flips = np.mean([res[i][1] for i in sel])
        return conf <= base_conf + 1e-9 and flips <= np.mean([base_res[i][1] for i in sel]) + 1e-9

    ranked = sorted((r for r in results if ok(r[1], ids)), key=lambda r: total(r[1], ids)[0])
    print(f"top {a.top} of {len(combos)} (all files):")
    for params, res in ranked[: a.top]:
        print("  ", row(params, res))

    # Leave-one-video-out: pick on the other videos, score on the held-out one.
    held = np.zeros(4)
    base_held = np.zeros(4)
    print("held-out folds:")
    for video, test in sorted(folds.items()):
        train = [i for i in ids if i not in test]
        params, res = min((r for r in results if ok(r[1], train)), key=lambda r: total(r[1], train)[0],
                          default=(base, base_res))
        held += sum(res[i][0] for i in test)
        base_held += sum(base_res[i][0] for i in test)
        print(f"  {video:<18} base {total(base_res, test)[0]:5.2f} → {total(res, test)[0]:5.2f}  {params}")
    for name, c in (("baseline", base_held), ("held-out", held)):
        print(f"{name} DER {100 * (c[1] + c[2] + c[3]) / c[0]:5.2f}  miss {100 * c[1] / c[0]:4.1f} "
              f"FA {100 * c[2] / c[0]:4.1f} conf {100 * c[3] / c[0]:4.1f}")


if __name__ == "__main__":
    main()
