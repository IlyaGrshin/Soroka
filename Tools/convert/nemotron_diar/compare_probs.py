"""Compares 10 ms speaker probabilities of a Swift run (<id>.f32, [T, 8]) with a reference (<id>.npy from nemo_ref.py).

    .venv/bin/python compare_probs.py <swift run dir> <ref dir>
"""

import sys
from pathlib import Path

import numpy as np

from common import compare_probs

run, ref = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(run.glob("*.f32")):
    r = ref / f"{f.stem}.npy"
    if not r.exists():
        continue
    p = np.fromfile(f, dtype="<f4").reshape(-1, 8)
    q = np.load(r)
    d, agree = compare_probs(p, q)
    p999 = np.quantile(d, 0.999)
    rows.append((f.stem, len(p), len(q), d.max(), d.mean(), p999, agree))
    print(f"{f.stem:<22} frames {len(p)}/{len(q)}  max|Δ| {d.max():.4f}  mean {d.mean():.2e}  p99.9 {p999:.4f}"
          f"  binary agreement {100 * agree:.3f}%")
if rows:
    print(f"ALL: max|Δ| {max(r[3] for r in rows):.4f}, min agreement {100 * min(r[6] for r in rows):.3f}%")
