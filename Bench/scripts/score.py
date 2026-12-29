#!/usr/bin/env python3
"""Score a soroka-bench ASR run: WER/CER (normalized), punctuation F1, RTFx.

usage: uv run scripts/score.py Bench/results/<run>/   (writes scores.json next to hypotheses.jsonl)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

from textnorm import normalize, punct_tokens, UNSPACED


def punct_f1(refs: list[str], hyps: list[str]) -> float | None:
    tp = fp = fn = 0
    for ref, hyp in zip(refs, hyps):
        r, h = punct_tokens(ref), punct_tokens(hyp)
        # Align on normalized words; only compare punctuation after words present in both, in order.
        hw = [w for w, _ in h]
        j = 0
        for word, p in r:
            try:
                k = hw.index(word, j)
            except ValueError:
                if p:
                    fn += 1
                continue
            q = h[k][1]
            j = k + 1
            if p and q:
                tp += p == q
                fp += p != q
                fn += p != q
            elif p:
                fn += 1
            elif q:
                fp += 1
    if tp + fp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def score(records: list[dict]) -> dict:
    refs = [normalize(r["ref"], r.get("lang")) for r in records]
    hyps = [normalize(r["hyp"], r.get("lang")) for r in records]
    keep = [i for i, r in enumerate(refs) if r]
    refs, hyps = [refs[i] for i in keep], [hyps[i] for i in keep]
    audio = sum(r["audio_s"] for r in records)
    compute = sum(r["compute_ms"] for r in records) / 1000
    punct_refs = [r.get("ref_punct") for r in records]
    out = {
        "n": len(records),
        "audio_s": round(audio, 2),
        "wer": round(100 * jiwer.wer(refs, hyps), 2) if refs else None,
        "cer": round(100 * jiwer.cer(refs, hyps), 2) if refs else None,
        "rtfx": round(audio / compute, 1) if compute else None,
        "mean_compute_ms": round(1000 * compute / max(len(records), 1), 1),
    }
    if all(r.get("lang") in UNSPACED for r in records):
        out["wer"] = None  # no words to count
    if any(punct_refs):
        pairs = [(p, r["hyp"]) for p, r in zip(punct_refs, records) if p]
        f1 = punct_f1([p for p, _ in pairs], [h for _, h in pairs])
        out["punct_f1"] = round(100 * f1, 1) if f1 is not None else None
    return out


def main(run: Path) -> None:
    records = [json.loads(l) for l in (run / "hypotheses.jsonl").read_text().splitlines() if l.strip()]
    records = [r for r in records if r.get("ref")]
    result = {"overall": score(records), "by_domain": {}, "by_lang": {}}
    for key, field in (("by_domain", "domain"), ("by_lang", "lang")):
        groups = defaultdict(list)
        for r in records:
            groups[r.get(field) or "unknown"].append(r)
        result[key] = {k: score(v) for k, v in sorted(groups.items())}
    perf = run / "perf.json"
    if perf.exists():
        p = json.loads(perf.read_text())
        result["engine"] = p.get("labels", {}).get("engine")
        result["size_bytes"] = int(p.get("labels", {}).get("size_bytes", 0) or 0)
        result["environment"] = p.get("environment")
    (run / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    o = result["overall"]
    print(f"{result.get('engine')}: WER {o['wer']}  CER {o['cer']}  punctF1 {o.get('punct_f1')}  RTFx {o['rtfx']}  n={o['n']}")
    for d, s in result["by_domain"].items():
        print(f"  {d:<20} WER {s['wer'] or '—':>6}  CER {s['cer'] or '—':>6}  n={s['n']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
