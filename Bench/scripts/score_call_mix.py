#!/usr/bin/env python3
"""Scores `soroka-bench call-mix` runs against the references of `make_mixed_calls.py`.

usage: uv run --with jiwer --with num2words scripts/score_call_mix.py <run> [<run> …] [--data Bench/data/calls_mix]
Per run: WER per language for the live "Я" channel (mic), the live "Собеседники" channel and the post-call pass
(app), the share of recognized speech whose language matches the reference turn, and for auto captions: WER per
language, the first decision time, switches and the share of app turns captioned in the right language at the end.
Hypothesis segments are assigned to the reference turn of their channel they overlap most.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textnorm import normalize  # noqa: E402


def assign(turns, t0, t1):
    best, score = None, -1e9
    for i, t in enumerate(turns):
        ov = min(t1, t["end"]) - max(t0, t["start"])
        if ov <= 0:
            ov = -min(abs(t0 - t["end"]), abs(t1 - t["start"]))
        if ov > score:
            best, score = i, ov
    return best


def wer(pairs):
    refs = [r for r, _ in pairs if r]
    hyps = [h for r, h in pairs if r]
    if not refs:
        return None, 0
    o = jiwer.process_words(refs, hyps)
    n = o.hits + o.substitutions + o.deletions
    return 100 * (o.substitutions + o.deletions + o.insertions) / n, n


def score_run(run: Path, data: Path):
    res = defaultdict(list)          # (pass, lang) → [(ref, hyp)]
    lang_ok = defaultdict(lambda: [0.0, 0.0])
    cap = defaultdict(list)
    cap_final_ok, cap_turns, first_decision, switches = 0, 0, [], 0
    timing = defaultdict(float)
    for f in sorted(run.glob("*.json")):
        r = json.loads(f.read_text())
        ref = json.loads((data / f"{r['id']}.json").read_text())
        timing["audio"] += r["audioSeconds"]
        timing["diar"] += r["diarizeMs"] / 1000
        timing["asr"] += r["finalAsrMs"] / 1000
        timing["live"] += r["liveMs"] / 1000
        for chan in ("mic", "app"):
            turns = [t for t in ref["turns"] if t["channel"] == chan]
            passes = [("live_me", [s for s in r["live"] if s["speaker"] == "me"])] if chan == "mic" else \
                [("live_others", [s for s in r["live"] if s["speaker"] == "others"]),
                 ("final", r["final"])]
            for name, segs in passes:
                if name == "final" and not segs:
                    continue
                hyp = defaultdict(list)
                for s in segs:
                    i = assign(turns, s["start"], s["end"])
                    hyp[i].append(s["text"])
                    if s.get("language"):
                        lang_ok[name][0] += (s["end"] - s["start"]) * (s["language"] == turns[i]["lang"])
                        lang_ok[name][1] += s["end"] - s["start"]
                for i, t in enumerate(turns):
                    res[(name, t["lang"])].append((normalize(t["text"], t["lang"]), normalize(" ".join(hyp[i]), t["lang"])))
        if r["captions"]:
            turns = [t for t in ref["turns"] if t["channel"] == "app"]
            hyp = defaultdict(list)
            events = r["captions"]
            decided = [e for e in events if e.get("language")]
            if decided:
                first_decision.append(decided[0]["t"])
            langs = [e["language"] for e in events if e.get("language")]
            switches += sum(1 for a, b in zip(langs, langs[1:]) if a != b)
            for e in events:
                if not e["committed"]:
                    continue
                if e["wordStarts"]:
                    for w, st in zip(e["committed"].split(), e["wordStarts"]):
                        hyp[assign(turns, st, st)].append(" " + w)
                else:
                    t = e["t"] - 0.7
                    hyp[assign(turns, t, t)].append(e["committed"])  # Parakeet pieces carry their own spaces
            for i, t in enumerate(turns):
                cap[t["lang"]].append((normalize(t["text"], t["lang"]), normalize("".join(hyp[i]), t["lang"])))
                at = t["end"] + 0.5
                lang = None
                for e in events:
                    if e["t"] <= at and e.get("language"):
                        lang = e["language"]
                cap_turns += 1
                cap_final_ok += lang == t["lang"]
    return res, lang_ok, cap, cap_final_ok, cap_turns, first_decision, switches, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data" / "calls_mix"))
    a = ap.parse_args()
    for run in a.runs:
        res, lang_ok, cap, ok, n, first, switches, timing = score_run(Path(run), Path(a.data))
        print(f"## {run}")
        print("| pass | WER ru | WER en | language correct |")
        print("|---|---|---|---|")
        for name in ("live_me", "live_others", "final"):
            ru, nru = wer(res.get((name, "ru"), []))
            en, nen = wer(res.get((name, "en"), []))
            lo = lang_ok.get(name)
            if ru is None and en is None:
                continue
            fmt = lambda w, n: f"{w:.2f} ({n})" if w is not None else "—"
            print(f"| {name} | {fmt(ru, nru)} | {fmt(en, nen)} | {100 * lo[0] / lo[1]:.1f}% |" if lo and lo[1] else
                  f"| {name} | {fmt(ru, nru)} | {fmt(en, nen)} | — |")
        if n:
            ru, _ = wer(cap.get("ru", []))
            en, _ = wer(cap.get("en", []))
            fd = sorted(first)
            print(f"captions: WER ru {ru if ru is None else round(ru, 2)} / en {en if en is None else round(en, 2)}; "
                  f"turns in the right language at turn end + 0.5 s: {100 * ok / n:.1f}% ({n}); switches {switches}; "
                  + (f"first decision at {fd[len(fd) // 2]:.2f} s (median audio time)" if fd else "fixed language"))
        h = max(timing["audio"], 1e-9) / 3600
        print(f"post-call per hour of app audio: diarization {timing['diar'] / h:.1f} s + ASR {timing['asr'] / h:.1f} s; "
              f"live path {timing['live'] / h:.1f} s/h (both channels, as fast as possible)\n")


if __name__ == "__main__":
    main()
