#!/usr/bin/env python3
"""Perf regression gate.

Fails (exit 1) if any critical-path metric's P95 exceeds its budget, or regresses by more than
--tolerance (default 10%) against the baseline file.

usage: uv run scripts/perf_gate.py <run>/perf.json [--baseline Bench/baselines/<suite>.json] [--update-baseline]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

# Mirrors SorokaMetrics.PerfBudgets (P50, P95) in milliseconds — Apple M4, AC power.
BUDGETS = {
    "dictation.hotkey_latency_ms": (2, 5),
    "dictation.first_buffer_ms": (15, 30),
    "dictation.capture_tail_ms": (15, 25),
    "dictation.asr_tail_ms": (80, 150),
    "dictation.post_ms": (2, 5),
    "dictation.insert_ms": (15, 30),
    "dictation.e2e_ms": (150, 300),
    "dictation.e2e_visible_ms": (150, 300),
    "model.load_ms": (150, 300),
}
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
    baseline_path = a.baseline or Path(__file__).parent.parent / "baselines" / f"{report['suite']}.json"
    baseline = json.loads(baseline_path.read_text())["metrics"] if baseline_path.exists() else {}

    failures = []
    print(f"{'metric':<48}{'p50':>9}{'p95':>9}{'budget95':>10}{'base95':>9}  status")
    for key in sorted(metrics):
        m = metrics[key]
        budget = BUDGETS.get(key)
        base = baseline.get(key)
        status = "ok"
        higher_better = key.startswith(HIGHER_IS_BETTER_PREFIXES)
        if budget and m["p95"] > budget[1]:
            status = "OVER BUDGET"
        elif base:
            if higher_better and m["p50"] < base["p50"] * (1 - a.tolerance):
                status = f"REGRESSED {m['p50'] / base['p50'] - 1:+.0%}"
            elif not higher_better and m["p95"] > base["p95"] * (1 + a.tolerance) and m["p95"] - base["p95"] > 1:
                status = f"REGRESSED {m['p95'] / base['p95'] - 1:+.0%}"
        if status != "ok":
            failures.append(key)
        b95 = f"{budget[1]:.0f}" if budget else "-"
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
