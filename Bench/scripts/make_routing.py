#!/usr/bin/env python3
"""Build routing.json from scored bench runs — "fastest variant within δ of the best quality".

For every (task, lang, latency) cell, candidates are the scored runs tagged for that cell.
A candidate qualifies if its error rate (CER for ru, WER otherwise) is within --delta points of the best.
Among qualifiers pick the lowest p95 latency (asr.segment_ms) — ties broken by size on disk.
The remaining qualifiers become fallbacks ordered heavy → light (the router takes the last under memory pressure).

usage: uv run scripts/make_routing.py --cells Bench/cells.json --out ../App/Resources/routing.json Bench/results/*/
"""
import argparse
import json
from pathlib import Path


def load_run(run: Path) -> dict | None:
    scores, perf = run / "scores.json", run / "perf.json"
    if not scores.exists() or not perf.exists():
        return None
    s, p = json.loads(scores.read_text()), json.loads(perf.read_text())
    engine = s.get("engine") or p["labels"]["engine"]
    latency = p["metrics"].get(f"asr.segment_ms[{engine}]", {}).get("p95")
    return {"run": run.name, "engine": engine, "manifest": p["labels"].get("manifest"), "scores": s,
            "p95_ms": latency, "size": s.get("size_bytes", 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--cells", type=Path, required=True,
                    help='[{"task":"dictation","language":"ru","latency":"interactive","manifest":"ru_dictation.jsonl"}]')
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    runs = [r for r in (load_run(p) for p in a.runs) if r]
    routes, report = [], []
    for cell in json.loads(a.cells.read_text()):
        metric = "cer" if cell["language"] == "ru" else "wer"
        cands = [r for r in runs if r["manifest"] == cell["manifest"]
                 and r["scores"]["overall"].get(metric) is not None and r["p95_ms"] is not None]
        if not cands:
            continue
        best = min(r["scores"]["overall"][metric] for r in cands)
        qualified = [r for r in cands if r["scores"]["overall"][metric] <= best + a.delta]
        qualified.sort(key=lambda r: (r["p95_ms"], r["size"]))
        primary = qualified[0]
        fallbacks = sorted(qualified[1:], key=lambda r: -r["size"])
        routes.append({
            "task": cell["task"], "language": cell["language"], "latency": cell["latency"],
            "engine": primary["engine"], "fallbacks": [r["engine"] for r in fallbacks], "parameters": {},
        })
        report.append(f"{cell['task']}/{cell['language']}/{cell['latency']}: {primary['engine']} "
                      f"({metric} {primary['scores']['overall'][metric]}, best {best}, p95 {primary['p95_ms']:.1f} ms)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"version": 1, "generatedFrom": [r["run"] for r in runs], "routes": routes},
                                ensure_ascii=False, indent=2))
    print("\n".join(report) or "no routes")


if __name__ == "__main__":
    main()
