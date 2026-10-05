#!/usr/bin/env python3
"""P50/P95 tables from the Debug app's developer journal, and journal-vs-journal regressions.

The journal (Settings → Диагностика → Инструменты разработчика) has one JSON line per session — metrics only:
`metrics` (per-session scalars) and `samples` (per-event values, pooled across sessions).

usage:
  python3 scripts/journal_report.py [journal files or dirs …] [--kind dictation] [--since 2026-10-06]
                                    [--label engine=gigaam…] [--json out.json]
  python3 scripts/journal_report.py --compare <before> <after> [--tolerance 0.10]
      # perf_gate-style: REGRESSED when P95 (P50 for higher-is-better keys) is worse by more than the tolerance
      # and by more than 1 ms; exit 1 if any key regressed.
Default input: ~/Library/Application Support/Soroka-Dev/journal
"""
import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_DIR = Path.home() / "Library/Application Support/Soroka-Dev/journal"
# Keys where bigger is better (or that are counts, not latencies) — not gated on P95.
HIGHER_IS_BETTER = {"speculative_hit", "partial_updates", "partials"}
NOT_LATENCY_PREFIXES = ("segments", "asr_passes", "audio_s", "turn_commits", "partial_rewrites", "dropped_events",
                        "captions", "duration_s", "footprint_mb")


def load(paths, kind=None, since=None, labels=()):
    records = []
    files = []
    for p in paths or [DEFAULT_DIR]:
        p = Path(p).expanduser()
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if kind and r.get("kind") != kind:
                continue
            if since and r.get("date", "") < since:
                continue
            if any(r.get("labels", {}).get(k) != v for k, v in labels):
                continue
            records.append(r)
    return records


def number(v):
    if isinstance(v, str):
        return {"inf": math.inf, "-inf": -math.inf}.get(v, math.nan)
    return float(v)


def pooled(records):
    out = {}
    for r in records:
        for k, v in r.get("metrics", {}).items():
            out.setdefault(k, []).append(number(v))
        for k, vs in r.get("samples", {}).items():
            out.setdefault(k, []).extend(number(v) for v in vs)
    return {k: [x for x in v if math.isfinite(x)] for k, v in out.items()}


def percentile(values, p):
    """Nearest-rank, same as DevStats.percentile in the app."""
    if not values:
        return math.nan
    s = sorted(values)
    rank = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return s[rank]


def summary(records):
    return {k: {"n": len(v), "p50": percentile(v, 50), "p95": percentile(v, 95), "max": max(v)}
            for k, v in sorted(pooled(records).items()) if v}


def print_table(stats, title):
    print(f"\n{title}")
    print(f"{'key':<52}{'n':>7}{'p50':>10}{'p95':>10}{'max':>10}")
    for k, s in stats.items():
        print(f"{k:<52}{s['n']:>7}{s['p50']:>10.1f}{s['p95']:>10.1f}{s['max']:>10.1f}")


def compare(before, after, tolerance):
    a, b = summary(before), summary(after)
    failures = []
    print(f"{'key':<52}{'p50 A':>9}{'p50 B':>9}{'p95 A':>9}{'p95 B':>9}  status")
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            print(f"{k:<52}{'':>36}  only in {'A' if k in a else 'B'}")
            continue
        x, y = a[k], b[k]
        status = "ok"
        if k in HIGHER_IS_BETTER:
            if y["p50"] < x["p50"] * (1 - tolerance):
                status = f"REGRESSED {y['p50'] / x['p50'] - 1:+.0%}" if x["p50"] else "REGRESSED"
        elif not k.startswith(NOT_LATENCY_PREFIXES):
            if y["p95"] > x["p95"] * (1 + tolerance) and y["p95"] - x["p95"] > 1:
                status = f"REGRESSED {y['p95'] / x['p95'] - 1:+.0%}" if x["p95"] else "REGRESSED"
            elif y["p95"] < x["p95"] * (1 - tolerance) and x["p95"] - y["p95"] > 1:
                status = f"improved {y['p95'] / x['p95'] - 1:+.0%}"
        if status.startswith("REGRESSED"):
            failures.append(k)
        print(f"{k:<52}{x['p50']:>9.1f}{y['p50']:>9.1f}{x['p95']:>9.1f}{y['p95']:>9.1f}  {status}")
    print(f"\nA: {len(before)} sessions, B: {len(after)} sessions")
    if failures:
        print(f"FAIL: {len(failures)} key(s) regressed: {', '.join(failures)}")
        return 1
    print("PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--kind", default="dictation")
    ap.add_argument("--since")
    ap.add_argument("--label", action="append", default=[], help="key=value filter on labels")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--tolerance", type=float, default=0.10)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    labels = [tuple(x.split("=", 1)) for x in a.label]
    if a.compare:
        before = load([a.compare[0]], a.kind, a.since, labels)
        after = load([a.compare[1]], a.kind, a.since, labels)
        return compare(before, after, a.tolerance)
    records = load(a.paths, a.kind, a.since, labels)
    if not records:
        print("no sessions")
        return 1
    stats = summary(records)
    print_table(stats, f"{len(records)} {a.kind} sessions, {records[0]['date']} … {records[-1]['date']}")
    by_engine = {}
    for r in records:
        by_engine.setdefault(r.get("labels", {}).get("engine", "?"), []).append(r)
    if len(by_engine) > 1:
        for engine, rs in sorted(by_engine.items()):
            keys = ("word_visible_ms", "word_inserted_ms", "fn_up_to_last_insert_ms", "cut_to_text_ms")
            print_table({k: v for k, v in summary(rs).items() if k in keys}, f"engine {engine}: {len(rs)} sessions")
    if a.json:
        a.json.write_text(json.dumps({"sessions": len(records), "metrics": stats}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
