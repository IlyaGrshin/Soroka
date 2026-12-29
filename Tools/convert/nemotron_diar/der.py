"""DER table for several runs (pyannote.metrics, overlap scored), optional alternative references.

    .venv/bin/python der.py --set ami [--collar 0.25] [--ref-dir out/fa_rttm] <run dir> [<run dir> …] [-v]
Same metric as the former Bench/scripts/score_live_diar.py (collar 0.25, skip_overlap=False) when --ref-dir is not given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from common import manifest


def read_rttm(path):
    ann = Annotation(uri=Path(path).stem)
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER" and float(p[4]) > 0:
            ann[Segment(float(p[3]), float(p[3]) + float(p[4]))] = p[7]
    return ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--collar", type=float, default=0.25)
    ap.add_argument("--ref-dir")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    items = manifest(args.set)
    print(f"{'run':<52} {'DER':>5} {'miss':>5} {'FA':>5} {'conf':>5}  files  (collar {args.collar}, ref "
          f"{'default' if not args.ref_dir else Path(args.ref_dir).name})")
    for run in args.runs:
        metric = DiarizationErrorRate(collar=args.collar, skip_overlap=False)
        tot = dict(total=0.0, miss=0.0, fa=0.0, conf=0.0)
        rows, n = [], 0
        for it in items:
            hyp = Path(run) / f"{it['id']}.rttm"
            if not hyp.exists():
                continue
            ref = Path(args.ref_dir) / f"{it['id']}.rttm" if args.ref_dir else it["rttm_path"]
            r, h = read_rttm(ref), read_rttm(hyp)
            d = metric(r, h, detailed=True)
            for k, key in (("total", "total"), ("miss", "missed detection"), ("fa", "false alarm"), ("conf", "confusion")):
                tot[k] += d[key]
            n += 1
            rows.append(f"    {it['id']:<20} DER {100 * d['diarization error rate']:5.1f}  miss {100 * d['missed detection'] / d['total']:5.1f}"
                        f"  FA {100 * d['false alarm'] / d['total']:5.1f}  conf {100 * d['confusion'] / d['total']:5.1f}")
        if not n:
            continue
        t = tot["total"]
        name = "/".join(Path(run).parts[-3:])
        print(f"{name:<52} {100 * (tot['miss'] + tot['fa'] + tot['conf']) / t:5.1f} {100 * tot['miss'] / t:5.1f}"
              f" {100 * tot['fa'] / t:5.1f} {100 * tot['conf'] / t:5.1f}  {n}")
        if args.v:
            print("\n".join(rows))


if __name__ == "__main__":
    main()
