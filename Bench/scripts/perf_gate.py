#!/usr/bin/env python3
"""Perf regression gate.

Fails (exit 1) if any critical-path metric's P95 exceeds its budget (the report's `budgets`, from
SorokaMetrics.PerfBudgets), or regresses by more than --tolerance (default 10%) against the baseline file.

usage: uv run scripts/perf_gate.py <run>/perf.json [--baseline Bench/baselines/<suite>.json] [--update-baseline]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HIGHER_IS_BETTER_PREFIXES = ("asr.rtfx",)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--tolerance", type=float, default=0.10)
    ap.add_argument("--update-baseline", action="store_true")
    a = ap.parse_args()

    report = json.loads(a.report.read_text())
    metrics = report["metrics"]
    # P50/P95 budgets in ms (SorokaMetrics.PerfBudgets, Apple M4, AC power), written into the report by soroka-bench.
    budgets = report.get("budgets")
    if budgets is None:
        print("note: no budgets in this report (written before they were added): only the baseline is checked")
        budgets = {}
    baseline_path = a.baseline or Path(__file__).parent.parent / "baselines" / f"{report['suite']}.json"
    baseline = json.loads(baseline_path.read_text())["metrics"] if baseline_path.exists() else {}

    failures = []
    print(f"{'metric':<48}{'p50':>9}{'p95':>9}{'budget95':>10}{'base95':>9}  status")
    for key in sorted(metrics):
        m = metrics[key]
        budget = budgets.get(key)
        base = baseline.get(key)
        status = "ok"
        higher_better = key.startswith(HIGHER_IS_BETTER_PREFIXES)
        if budget and m["p95"] > budget["p95"]:
            status = "OVER BUDGET"
        elif base:
            if higher_better and m["p50"] < base["p50"] * (1 - a.tolerance):
                status = f"REGRESSED {m['p50'] / base['p50'] - 1:+.0%}"
            elif not higher_better and m["p95"] > base["p95"] * (1 + a.tolerance) and m["p95"] - base["p95"] > 1:
                status = f"REGRESSED {m['p95'] / base['p95'] - 1:+.0%}"
        if status != "ok":
            failures.append(key)
        b95 = f"{budget['p95']:.0f}" if budget else "-"
        base95 = f"{base['p95']:.1f}" if base else "-"
        print(f"{key:<48}{m['p50']:>9.2f}{m['p95']:>9.2f}{b95:>10}{base95:>9}  {status}")

    if a.update_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.report, baseline_path)
        print(f"baseline updated: {baseline_path}")
        return 0
    if failures:
        print(f"\nFAIL: {len(failures)} metric(s): {', '.join(failures)}")
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
