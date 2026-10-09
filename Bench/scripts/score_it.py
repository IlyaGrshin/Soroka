#!/usr/bin/env python3
"""Design/development vocabulary score: term accuracy (exact written form) + WER of soroka-bench ASR runs.

usage: uv run --with jiwer --with num2words scripts/score_it.py <run dir>... [--manifest manifests/tts_it_ru.jsonl] [-v]

Term accuracy: share of the manifest's `terms` found in the hypothesis as whole words in their exact written form:
Latin terms case-sensitively («Figma», not «figma» or «фигма»), Cyrillic jargon ignoring case, ё/е and hyphen/space
(«пул-реквест» = «пул реквест»). Reported separately for the IT sentences (`tts_it`, the gain) and for the collision
sentences (`tts_it_collision`: ordinary words and names such as «салат из редиса» that must stay as they are).
WER uses `textnorm.normalize` (case and punctuation ignored).
"""
import argparse
import json
import re
from pathlib import Path

import jiwer

from textnorm import normalize

LATIN = re.compile(r"[A-Za-z]")


def found(term: str, hyp: str) -> bool:
    if LATIN.search(term):
        return re.search(r"(?<![\w])" + re.escape(term) + r"(?![\w])", hyp) is not None
    def norm(text: str) -> str:
        return " " + " ".join(re.sub(r"[^\w]", " ", text.lower().replace("ё", "е")).split()) + " "
    return norm(term) in norm(hyp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent.parent / "manifests" / "tts_it_ru.jsonl")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    items = {}
    for line in args.manifest.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            items[item["id"]] = item
    for run in args.runs:
        path = run if run.name == "hypotheses.jsonl" else next(run.rglob("hypotheses.jsonl"))
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        out = []
        for domain in ("tts_it", "tts_it_collision"):
            rs = [r for r in records if items.get(r["id"], {}).get("domain") == domain]
            if not rs:
                continue
            refs = [normalize(r["ref"], "ru") for r in rs]
            hyps = [normalize(r["hyp"], "ru") for r in rs]
            ok = total = 0
            latin_ok = latin_total = 0
            misses = []
            for r in rs:
                for term in items[r["id"]]["terms"]:
                    hit = found(term, r["hyp"])
                    total += 1
                    ok += hit
                    if LATIN.search(term):
                        latin_total += 1
                        latin_ok += hit
                    if not hit:
                        misses.append((term, r["hyp"]))
            latin = f" (Latin {100 * latin_ok / latin_total:.1f}%, Cyrillic {100 * (ok - latin_ok) / max(1, total - latin_total):.1f}%)" if latin_total else ""
            out.append(f"{domain}: terms {100 * ok / total:5.1f}% ({ok}/{total}){latin}  WER {100 * jiwer.wer(refs, hyps):5.2f}  n={len(rs)}")
            if args.verbose:
                out += [f"    miss {t}: {h}" for t, h in misses]
        print(f"{path.parent}\n  " + "\n  ".join(out))


if __name__ == "__main__":
    main()
