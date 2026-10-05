#!/usr/bin/env python3
"""Contextual-biasing score: term recall + WER of one or more soroka-bench ASR runs.

usage: uv run scripts/score_bias.py <run dir>... [--manifest manifests/tts_bias_ru.jsonl]

Term recall: share of the manifest's `terms` (surface forms) found in the hypothesis as whole words
(case-insensitive, ё = е, punctuation ignored). Runs on sets without `terms` (e.g. FLEURS) report WER only.
"""
import argparse
import json
import re
from pathlib import Path

import jiwer

from textnorm import normalize


def words(text: str) -> str:
    text = text.lower().replace("ё", "е")
    return " " + " ".join(re.sub(r"[^\w\s-]", " ", text).split()) + " "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent.parent / "manifests" / "tts_bias_ru.jsonl")
    args = ap.parse_args()
    terms = {}
    if args.manifest.exists():
        for line in args.manifest.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                terms[item["id"]] = item.get("terms", [])
    for run in args.runs:
        path = run if run.name == "hypotheses.jsonl" else next(run.rglob("hypotheses.jsonl"))
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        scored = [r for r in records if r.get("ref") and normalize(r["ref"], r.get("lang"))]
        refs = [normalize(r["ref"], r.get("lang")) for r in scored]
        hyps = [normalize(r["hyp"], r.get("lang")) for r in scored]
        wer = 100 * jiwer.wer(refs, hyps)
        found = total = 0
        misses = []
        for r in records:
            for term in terms.get(r["id"], []):
                total += 1
                if words(term) in words(r["hyp"]):
                    found += 1
                else:
                    misses.append((term, r["hyp"]))
        recall = f"term recall {100 * found / total:5.1f}% ({found}/{total})" if total else "term recall    n/a"
        print(f"{recall}  WER {wer:5.2f}  n={len(records)}  {path.parent}")
    if misses and len(args.runs) == 1:
        for term, hyp in misses:
            print(f"  miss {term}: {hyp}")


if __name__ == "__main__":
    main()
