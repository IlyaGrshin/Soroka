"""Scores `soroka-bench live-diarize` runs: DER (collar 0.25, overlap scored), speaker-change precision/recall/F1,
label flips per minute (hyp vs reference), label latency and compute per audio second.

    uv run --with pyannote.metrics scripts/score_live_diar.py manifests/diar_ru.jsonl results/live_diar/<run> [<run> …]

Change points: between consecutive segments of different speakers (reference segments < 0.5 s — backchannels —
are ignored). A hypothesis change matches a reference change if it falls within ±0.5 s of the reference gap
[prev.end, next.start]; matching is one-to-one, in time order.
"""

import json
import sys
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate


def read_rttm(path):
    segs = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER":
            s, d = float(p[3]), float(p[4])
            segs.append((s, s + d, p[7]))
    return sorted(segs)


def annotation(segs, uri):
    ann = Annotation(uri=uri)
    for s, e, lab in segs:
        if e > s:
            ann[Segment(s, e)] = lab
    return ann


def turns(segs, min_len=0.0, bridge=0.5):
    """Speaker sequence: same-speaker segments closer than `bridge` merged, short ones dropped."""
    out = []
    for s, e, lab in sorted(x for x in segs if x[1] - x[0] >= min_len):
        if out and out[-1][2] == lab and s - out[-1][1] < bridge:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, lab])
    return out


def changes(seq):
    return [(min(a[1], b[0]), max(a[1], b[0])) for a, b in zip(seq, seq[1:]) if a[2] != b[2]]


def change_f1(ref, hyp, tol=0.5):
    rc = changes(turns(ref, min_len=0.5))
    hc = [(a + b) / 2 for a, b in changes(turns(hyp, bridge=0.05))]
    used, hits = set(), 0
    for t in hc:
        for i, (a, b) in enumerate(rc):
            if i not in used and a - tol <= t <= b + tol:
                used.add(i)
                hits += 1
                break
    p = hits / len(hc) if hc else 0.0
    r = hits / len(rc) if rc else 0.0
    return len(rc), len(hc), hits, p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score(manifest, run):
    items = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    base = Path(manifest).parent
    metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    tot = {"total": 0, "miss": 0, "fa": 0, "conf": 0}
    ref_ch = hyp_ch = hits = 0
    minutes = 0.0
    lat50, lat95, cost, spk = [], [], [], []
    rows = []
    for it in items:
        hyp_path = Path(run) / f"{it['id']}.rttm"
        if not hyp_path.exists():
            continue
        ref, hyp = read_rttm(base / it["rttm"]), read_rttm(hyp_path)
        d = metric(annotation(ref, it["id"]), annotation(hyp, it["id"]), detailed=True)
        for k, key in (("total", "total"), ("miss", "missed detection"), ("fa", "false alarm"), ("conf", "confusion")):
            tot[k] += d[key]
        info = json.loads((Path(run) / f"{it['id']}.json").read_text())
        n_ref, n_hyp, h, p, r, f = change_f1(ref, hyp)
        ref_ch += n_ref
        hyp_ch += n_hyp
        hits += h
        minutes += info["audio_s"] / 60
        lat50.append(info["latency_p50_s"])
        lat95.append(info["latency_p95_s"])
        cost.append(info["ms_per_audio_s"])
        spk.append(f"{info['speakers']}/{len({x[2] for x in ref})}")
        rows.append(f"  {it['id']:<10} DER {100 * d['diarization error rate']:5.1f}  conf {100 * d['confusion'] / d['total']:5.1f}"
                    f"  changes P/R/F1 {p:.2f}/{r:.2f}/{f:.2f}  flips/min {n_hyp / (info['audio_s'] / 60):4.1f}"
                    f" (ref {n_ref / (info['audio_s'] / 60):4.1f})  speakers {spk[-1]}")
    if not rows:
        return None
    p = hits / hyp_ch if hyp_ch else 0
    r = hits / ref_ch if ref_ch else 0
    f = 2 * p * r / (p + r) if p + r else 0
    return {
        "DER": 100 * (tot["miss"] + tot["fa"] + tot["conf"]) / tot["total"],
        "miss": 100 * tot["miss"] / tot["total"], "fa": 100 * tot["fa"] / tot["total"], "conf": 100 * tot["conf"] / tot["total"],
        "P": p, "R": r, "F1": f, "flips_min": hyp_ch / minutes, "ref_flips_min": ref_ch / minutes,
        "lat50": sum(lat50) / len(lat50), "lat95": max(lat95), "ms_per_s": sum(cost) / len(cost), "speakers": " ".join(spk),
        "rows": rows,
    }


def main():
    manifest, runs = sys.argv[1], sys.argv[2:]
    verbose = "-v" in runs
    runs = [r for r in runs if r != "-v"]
    print(f"{'run':<44} {'DER':>5} {'miss':>5} {'FA':>5} {'conf':>5}  {'chg P/R/F1':<14} {'flips/min':>9} {'ref':>5}"
          f" {'lat50':>5} {'lat95':>5} {'ms/s':>6}  speakers")
    for run in runs:
        s = score(manifest, run)
        if s is None:
            continue
        print(f"{Path(run).name:<44} {s['DER']:5.1f} {s['miss']:5.1f} {s['fa']:5.1f} {s['conf']:5.1f}  "
              f"{s['P']:.2f}/{s['R']:.2f}/{s['F1']:.2f} {s['flips_min']:9.1f} {s['ref_flips_min']:5.1f}"
              f" {s['lat50']:5.2f} {s['lat95']:5.2f} {s['ms_per_s']:6.1f}  {s['speakers']}")
        if verbose:
            print("\n".join(s["rows"]))


if __name__ == "__main__":
    main()
