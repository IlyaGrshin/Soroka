#!/usr/bin/env python3
"""Duel summary: quality × speed × size per engine variant and test set → markdown.

Besides overall WER/CER (scores.json), reports WER/CER on the "plain" subset of each set: items where NO engine's
hypothesis contains digits or Latin letters. Golos references spell everything in Cyrillic words ("эйрподс про",
"тысячу семьсот"), so engines that write "AirPods Pro" / "1 700" (better for dictation) are penalized overall;
the plain subset compares recognition accuracy without formatting effects.

usage: uv run scripts/summarize_duel.py results/duel_ru [more run dirs or parents …] [--out results/summary_ru.md]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import jiwer

from textnorm import normalize

# Formatting that references may spell differently: digits always; Latin script only for Russian sets.
FORMAT = {"ru": re.compile(r"[0-9A-Za-z]"), "en": re.compile(r"[0-9]")}


def runs(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        out += [p] if (p / "hypotheses.jsonl").exists() else sorted(d for d in p.iterdir() if (d / "hypotheses.jsonl").exists())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    by_set: dict[str, dict[str, dict]] = defaultdict(dict)
    for run in runs(a.paths):
        perf = json.loads((run / "perf.json").read_text())
        engine = perf["labels"]["engine"]
        manifest = perf["labels"]["manifest"].removesuffix(".jsonl")
        rows = [json.loads(l) for l in (run / "hypotheses.jsonl").read_text().splitlines() if l.strip()]
        scores = json.loads((run / "scores.json").read_text())["overall"] if (run / "scores.json").exists() else {}
        seg = perf["metrics"].get(f"asr.segment_ms[{engine}]", {})
        by_set[manifest][engine] = {
            "rows": {r["id"]: r for r in rows}, "scores": scores, "p50": seg.get("p50"), "p95": seg.get("p95"),
            "size": int(perf["labels"].get("size_bytes", 0) or 0),
        }

    lines = ["# Duel summary", ""]
    for manifest, engines in sorted(by_set.items()):
        common = set.intersection(*(set(e["rows"]) for e in engines.values()))
        lang = next(iter(next(iter(engines.values()))["rows"].values()))["lang"]
        fmt = FORMAT.get(lang, FORMAT["ru"])
        plain = [i for i in common
                 if all(not fmt.search(e["rows"][i]["hyp"]) for e in engines.values())
                 and normalize(next(iter(engines.values()))["rows"][i].get("ref") or "", lang)]
        lines += [f"## {manifest}", "",
                  f"Plain subset (no {'digits/Latin' if lang == 'ru' else 'digits'} in any hypothesis): {len(plain)} of {len(common)} items.", "",
                  "| engine | size | WER | CER | punct F1 | WER plain | CER plain | ms/utt P50 | P95 | RTFx |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for engine, e in sorted(engines.items(), key=lambda kv: kv[1]["scores"].get("cer") or 99):
            lang = next(iter(e["rows"].values()))["lang"]
            refs = [normalize(e["rows"][i]["ref"], lang) for i in plain]
            hyps = [normalize(e["rows"][i]["hyp"], lang) for i in plain]
            wp = round(100 * jiwer.wer(refs, hyps), 2) if plain else None
            cp = round(100 * jiwer.cer(refs, hyps), 2) if plain else None
            s = e["scores"]
            size = f"{e['size'] / 2**20:.0f} MB" if e["size"] else "system"
            p50 = f"{e['p50']:.0f}" if e["p50"] is not None else "-"
            p95 = f"{e['p95']:.0f}" if e["p95"] is not None else "-"
            lines.append(f"| {engine} | {size} | {s.get('wer')} | {s.get('cer')} | {s.get('punct_f1') or '-'} | "
                         f"{wp} | {cp} | {p50} | {p95} | {s.get('rtfx')} |")
        lines.append("")
    text = "\n".join(lines)
    if a.out:
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
