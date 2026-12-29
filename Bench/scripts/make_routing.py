#!/usr/bin/env python3
"""Build routing.json from bench results — "fastest / lightest variant within δ of the best quality".

Inputs:
  * scored bench runs under --results (every `<run>/perf.json` + `<run>/scores.json`, any depth): `asr` runs give
    WER and P95 `asr.segment_ms`, `asr-stream` runs give WER and P95 `live.hop_ms` (cost = ms of compute per audio
    second at the candidate's hop);
  * `cells.json`: installable model variants (`models`), routing cells (task × language, candidates, test sets),
    manual measurements for what the bench does not record yet (diarization DER, …) and manual pins.

Per cell (task, language) and condition (normal | lowPower | hot | lowMemory):
  1. best[set] = lowest error among the cell's candidates on each test set;
  2. a candidate qualifies if it was measured on at least one of the cell's sets and is within δ of best[set] on
     every set it was measured on (WER and CER δ = 0.5 pp, DER δ = 1 pp);
  3. objective "latency" (normal, lowPower, hot): lowest mean P95 latency / compute cost; latencies within
     `latencyTie` (10%) of the fastest are a tie, broken by size. Objective "size" (lowMemory): smallest, then fastest;
  4. a pin in cells.json overrides the pick (the rule's pick and the reason stay in the evidence);
  5. fallbacks, in order: the other qualified candidates (same objective), then measured ones by quality gap, then
     unmeasured ones as listed. The app takes the first installed one.
Condition parameters (e.g. a longer captions hop when hot) are merged into every choice of that condition's cell;
their measured effect (`conditionMeasurements`: compute per audio second, word latency, WER, flicker vs normal, with
run ids) goes into that condition's evidence.

usage: python3 scripts/make_routing.py [--results results] [--cells cells.json] \
           [--out ../Packages/SorokaKit/Sources/SorokaRouter/Resources/routing.json] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CONDITIONS = ["normal", "lowPower", "hot", "lowMemory"]


def load_runs(results: Path) -> list[dict]:
    """Scored asr / asr-stream runs: one record per run (engine label, size, set, WER, latency)."""
    runs = []
    if not results.exists():
        return runs
    for perf_path in sorted(results.rglob("perf.json")):
        run = perf_path.parent
        scores_path = run / "scores.json"
        if not scores_path.exists():
            continue
        try:
            p, s = json.loads(perf_path.read_text()), json.loads(scores_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        suite = p.get("suite")
        if suite not in ("asr", "asr-stream"):
            continue
        labels = p.get("labels", {})
        label = s.get("engine") or labels.get("engine")
        manifest = labels.get("manifest")
        wer, cer = (s.get("overall", {}).get(k) for k in ("wer", "cer"))  # no WER for scripts without spaces
        if not label or not manifest or (wer is None and cer is None):
            continue
        metrics = p.get("metrics", {})
        key = f"asr.segment_ms[{label}]" if suite == "asr" else next((k for k in metrics if k.startswith("live.hop_ms")), None)
        latency = metrics.get(key, {}).get("p95") if key else None
        runs.append({
            "run": str(run.relative_to(results)), "name": run.name, "suite": suite, "engine": label,
            "sizeBytes": int(s.get("size_bytes") or labels.get("size_bytes") or 0),
            "set": Path(manifest).stem, "wer": wer, "cer": cer, "latency": latency,
        })
    return runs


def matches(matcher: dict, run: dict, params: dict) -> bool:
    if matcher["engine"] != run["engine"]:
        return False
    if "sizeBytes" in matcher and matcher["sizeBytes"] != run["sizeBytes"]:
        return False
    return all(params.get(k) == v for k, v in matcher.get("parameters", {}).items())


def subset(small: dict, big: dict) -> bool:
    return all(big.get(k) == v for k, v in small.items())


def choice(models: dict, cand: dict, cell_params: dict, cond_params: dict) -> dict:
    m = models[cand["model"]]
    params = {**m.get("parameters", {}), **cell_params, **cand.get("parameters", {}), **cond_params}
    return {"model": cand["model"], "engine": m["engine"], "variant": m["variant"], "compute": m["compute"],
            "files": m["files"], "parameters": params}


def measure(cell: dict, cand: dict, cfg: dict, runs: list[dict]) -> dict[str, dict]:
    """set → {metric value, latency, source} for one candidate (newest bench run, else a manual measurement)."""
    metric, kind, sets = cell.get("metric"), cell.get("latency"), cell.get("sets", [])
    params = cand.get("parameters", {})
    out: dict[str, dict] = {}
    if metric in ("wer", "cer"):
        suite = "asr" if kind == "asr" else "asr-stream"
        matchers = cand.get("bench") or cfg["models"][cand["model"]].get("bench", [])
        for run in sorted(runs, key=lambda r: r["name"]):
            if run[metric] is None or run["suite"] != suite or run["set"] not in sets or not any(matches(m, run, params) for m in matchers):
                continue
            latency = run["latency"]
            if kind == "stream" and latency is not None:
                hop = float(params["hop"]) if "hop" in params else cell.get("hopSeconds", {}).get(params.get("latency"))
                latency = round(latency / hop, 1) if hop else None
            out[run["set"]] = {"value": run[metric], "latency": latency, "run": run["run"]}  # newest wins
    for m in cfg.get("measurements", []):
        if m["model"] != cand["model"] or m["set"] not in sets or m["set"] in out:
            continue
        if not subset(m.get("parameters", {}), params) or metric not in m:
            continue
        out[m["set"]] = {"value": m[metric], "latency": m.get("costMsPerSecond", m.get("p95Ms")), "source": m["source"]}
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else None


def key_of(c: dict) -> str:
    params = c.get("parameters", {})
    return c["model"] + ("" if not params else "{" + ",".join(f"{k}={v}" for k, v in sorted(params.items())) + "}")


def build_cell(cell: dict, cfg: dict, runs: list[dict]) -> tuple[list[dict], dict]:
    models = cfg["models"]
    metric = cell.get("metric")
    delta = cfg["delta"].get(metric) if metric else None
    cands = cell["candidates"]
    stats = []
    for cand in cands:
        meas = measure(cell, cand, cfg, runs) if metric else {}
        stats.append({"cand": cand, "meas": meas, "latency": mean(v["latency"] for v in meas.values()),
                      "size": models[cand["model"]]["sizeMB"]})
    best = {}
    for st in stats:
        for s, v in st["meas"].items():
            best[s] = min(best.get(s, v["value"]), v["value"])
    for st in stats:
        gaps = [v["value"] - best[s] for s, v in st["meas"].items()]
        st["gap"] = round(max(gaps), 2) if gaps else None
        st["qualified"] = bool(gaps) and delta is not None and max(gaps) <= delta + 1e-9

    evidence = {
        "metric": metric, "delta": delta, "sets": cell.get("sets", []), "best": best,
        "note": cell.get("note"),
        "conditionMeasurements": cell.get("conditionMeasurements"),
        "candidates": [{
            "model": st["cand"]["model"], "parameters": st["cand"].get("parameters", {}), "sizeMB": st["size"],
            "qualified": st["qualified"], "gap": st["gap"], "latency": st["latency"],
            "latencyKind": {"asr": "P95 ms per utterance", "stream": "compute ms per audio second (P95 hop)",
                            "cost": "compute ms per audio second"}.get(cell.get("latency")),
            "measurements": {s: v for s, v in st["meas"].items()},
        } for st in stats],
    }

    cells = []
    tie = cfg.get("latencyTie", 0.1)
    for cond in CONDITIONS:
        objective = cfg["conditions"][cond]["objective"]
        qualified = [st for st in stats if st["qualified"]]
        if objective == "latency":
            fastest = min((st["latency"] for st in qualified if st["latency"] is not None), default=None)
            def order(st):
                lat = st["latency"]
                tied = lat is not None and fastest is not None and lat <= fastest * (1 + tie)
                return (0 if tied else 1, st["size"] if tied else (lat if lat is not None else float("inf")), st["size"])
        else:
            def order(st):
                return (st["size"], st["latency"] if st["latency"] is not None else float("inf"))
        ranked = sorted(qualified, key=order)
        measured = sorted((st for st in stats if not st["qualified"] and st["meas"]), key=lambda st: st["gap"])
        unmeasured = [st for st in stats if not st["meas"]]
        ordered = [st["cand"] for st in ranked + measured + unmeasured]
        rule_pick = ranked[0]["cand"] if ranked else None
        pin = cell.get("pins", {}).get(cond) or cell.get("pins", {}).get("*")
        if pin:
            pinned = next(c for c in cands if c["model"] == pin["model"]
                          and subset(pin.get("parameters", {}), c.get("parameters", {})))
            ordered = [pinned] + [c for c in ordered if c is not pinned]
        if not ordered:
            continue
        cell_params, cond_params = cell.get("parameters", {}), cell.get("conditionParameters", {}).get(cond, {})
        choices, seen = [], set()
        for c in ordered:
            ch = choice(models, c, cell_params, cond_params)
            k = key_of(ch)
            if k not in seen:
                seen.add(k)
                choices.append(ch)
        primary = next(st for st in stats if st["cand"] is ordered[0])
        if pin:
            how = f"pinned: {pin['reason']}" + (f" (rule: {key_of(rule_pick)})" if rule_pick and rule_pick is not pin else "")
        elif primary["qualified"]:
            how = (f"{'lightest' if objective == 'size' else 'fastest'} within δ {delta} {metric.upper()}: "
                   + ", ".join(f"{s} {v['value']} (best {best[s]})" for s, v in primary["meas"].items())
                   + (f", latency {primary['latency']}" if primary["latency"] is not None else "")
                   + f", {primary['size']} MB")
        else:
            how = "no candidate measured: first listed"
        sources = {v.get("run") or v.get("source") for st in stats for v in st["meas"].values()}
        # Measured cost / latency / quality of the condition's parameters (cells.json `conditionMeasurements`).
        cond_meas = [m for m in cell.get("conditionMeasurements", []) if m.get("condition") == cond]
        for m in cond_meas:
            how += f"; {cond} {m['summary']}"
            sources |= set(m.get("runs", []))
        sources = sorted(sources)
        cells.append({
            "task": cell["task"], "language": cell["language"], "condition": cond,
            "choices": choices,
            "evidence": {"objective": objective, "summary": how, "rulePick": key_of(rule_pick) if rule_pick else None,
                         "sources": sources},
        })
    return cells, evidence


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=BENCH / "results")
    ap.add_argument("--cells", type=Path, default=BENCH / "cells.json")
    ap.add_argument("--out", type=Path,
                    default=BENCH.parent / "Packages/SorokaKit/Sources/SorokaRouter/Resources/routing.json")
    ap.add_argument("--check", action="store_true", help="exit 1 if --out differs from what would be generated")
    a = ap.parse_args()

    cfg = json.loads(a.cells.read_text())
    runs = load_runs(a.results)
    cells, evidence = [], {}
    for cell in cfg["cells"]:
        built, ev = build_cell(cell, cfg, runs)
        cells += built
        evidence[f"{cell['task']}/{cell['language']}"] = ev
    used = sorted({s for c in cells for s in c["evidence"]["sources"]})
    table = {
        "version": 2,
        "generator": "Bench/scripts/make_routing.py",
        "rule": "fastest (P95 latency / compute per audio second; ±10% = tie → lighter) within δ of the best per test "
                "set (WER 0.5 pp, DER 1 pp); lowMemory: lightest within δ; pins where noted",
        "sources": used,
        "cells": cells,
        "evidence": evidence,
    }
    text = json.dumps(table, ensure_ascii=False, indent=1) + "\n"
    if a.check:
        same = a.out.exists() and a.out.read_text() == text
        print("routing.json is up to date" if same else f"routing.json is stale: run {Path(sys.argv[0]).name}")
        sys.exit(0 if same else 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    width = max(len(f"{c['task']}/{c['language']}/{c['condition']}") for c in cells)
    for c in cells:
        p = c["choices"][0]
        print(f"{c['task'] + '/' + c['language'] + '/' + c['condition']:<{width}}  {p['engine']} {p['variant']} {p['compute']}"
              f"  (+{len(c['choices']) - 1} fallbacks)  — {c['evidence']['summary'][:110]}")
    print(f"{len(cells)} cells from {len(runs)} runs → {a.out}")


if __name__ == "__main__":
    main()
