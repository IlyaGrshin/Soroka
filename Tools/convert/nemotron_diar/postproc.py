"""Post-processing variants on saved 10 ms probabilities (no model run) + speech-coverage diagnostics.

    .venv/bin/python postproc.py <run dir with <id>.npy + <id>.json> --set ami --bridge 0.5 [--onset 0.5] [--pad 0]
Writes <run>_b<bridge>[_o<onset>][_p<pad>]/<id>.{rttm,json} for score.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import manifest, write_rttm


def turns(probs, onset=0.5, bridge=0.0, pad=0.0, frame=0.01):
    out = []
    for s in range(probs.shape[1]):
        on = np.concatenate([[False], probs[:, s] > onset, [False]])
        d = np.diff(on.astype(np.int8))
        segs = [[b * frame, e * frame] for b, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
        merged = []
        for a, b in segs:
            a, b = max(0.0, a - pad), b + pad
            if merged and a - merged[-1][1] < bridge:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out += [(a, b, s) for a, b in merged]
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--set", required=True)
    ap.add_argument("--bridge", type=float, default=0.5)
    ap.add_argument("--onset", type=float, default=0.5)
    ap.add_argument("--pad", type=float, default=0.0)
    args = ap.parse_args()
    run = Path(args.run)
    tag = f"_b{args.bridge:g}" + (f"_o{args.onset:g}" if args.onset != 0.5 else "") + (f"_p{args.pad:g}" if args.pad else "")
    dst = run.with_name(run.name + tag)
    dst.mkdir(parents=True, exist_ok=True)
    for it in manifest(args.set):
        f = run / f"{it['id']}.npy"
        if f.exists():
            p = np.load(f)
        elif (run / f"{it['id']}.f32").exists():  # Swift run (soroka-bench --dump-probs)
            p = np.fromfile(run / f"{it['id']}.f32", dtype="<f4").reshape(-1, 8)
        else:
            continue
        t = turns(p, args.onset, args.bridge, args.pad)
        write_rttm(dst / f"{it['id']}.rttm", it["id"], t)
        (dst / f"{it['id']}.json").write_text((run / f"{it['id']}.json").read_text())
        ref = [l.split() for l in it["rttm_path"].read_text().splitlines() if l.startswith("SPEAKER")]
        ref_s = sum(float(x[4]) for x in ref)
        print(f"{it['id']}: ref speech {ref_s:.0f} s, hyp speech {sum(b - a for a, b, _ in t):.0f} s "
              f"(raw >0.5: {(p > 0.5).sum() * 0.01:.0f} s)")
    print(dst)


if __name__ == "__main__":
    main()
