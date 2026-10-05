#!/usr/bin/env python3
"""Language ID from recognizer confidence: fit + cross-validate a logistic model on `soroka-bench lid` features.

usage: uv run --with numpy --with scikit-learn scripts/lid_eval.py <run>/features.jsonl [--md out.md]
Prints accuracy per set × duration for: the identifier's own decision (as shipped), a one-feature rule, logistic
models on GigaAM-only / Parakeet-only / both feature sets (5-fold CV grouped by utterance), latency, and the
weights of the "both" model fitted on everything (paste into `LanguageIdentifier.weights`).
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

NAMES = ["emit_logp", "max_p", "blank_p", "entropy", "unsure", "token_rate", "chars_per_s"]
N = len(NAMES)
# GigaAM-only confidence above which the cascade skips Parakeet (LanguageIdentifier.cascadeConfidence).
CASCADE = 0.95


def stats_features(s, chars, seconds):
    # Same as LanguageIdentifier.features (Swift).
    if not s or s["steps"] == 0:
        return [-3, 0.5, 1, 1, 1, 0, 0]
    emitted = s["emitted"]
    return [s["sumEmitLogProb"] / emitted if emitted else -3, s["sumMaxProb"] / s["steps"], s["sumBlankProb"] / s["steps"],
            s["sumEntropy"] / s["steps"], s["unsureEmissions"] / emitted if emitted else 1,
            emitted / max(1, s["frames"]), chars / max(seconds, 0.1)]


def row_features(r):
    return (stats_features(r.get("ru"), r["ruChars"], r["audioSeconds"])
            + stats_features(r.get("en"), r["enChars"], r["audioSeconds"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--md")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.features) if l.strip()]
    X = np.array([row_features(r) for r in rows])
    y = np.array([1 if r["lang"] == "ru" else 0 for r in rows])
    groups = np.array([hash((r["set"], r["id"])) for r in rows])
    sets = sorted({r["set"] for r in rows})
    durs = sorted({r["duration"] for r in rows})
    preds = {}
    preds["shipped"] = np.array([1 if r.get("decision") == "ru" else 0 for r in rows])
    preds["rule: emit logp"] = (X[:, 0] > X[:, N]).astype(int)
    confidence_only = list(range(5)) + list(range(N, N + 5))
    for name, cols in (("LR GigaAM only", list(range(N))), ("LR Parakeet only", list(range(N, 2 * N))),
                       ("LR both, confidence only", confidence_only), ("LR both", list(range(2 * N)))):
        p = np.zeros(len(rows))
        for tr, te in GroupKFold(5).split(X, y, groups):
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[tr][:, cols], y[tr])
            p[te] = m.predict_proba(X[te][:, cols])[:, 1]
        preds[name] = (p >= 0.5).astype(int)
        preds[name + " (p)"] = p
    # Cascade (shipped design): GigaAM alone when it is sure (≥ CASCADE), else both recognizers.
    pg, pb = preds["LR GigaAM only (p)"], preds["LR both (p)"]
    sure = np.maximum(pg, 1 - pg) >= CASCADE
    preds["cascade"] = (np.where(sure, pg, pb) >= 0.5).astype(int)
    out = []
    header = "| method | " + " | ".join(f"{d:g} s" for d in durs) + " |"
    out.append("Accuracy, all sets (RU and EN pooled):\n")
    out.append(header)
    out.append("|---" * (len(durs) + 1) + "|")
    for name, pr in preds.items():
        if name.endswith("(p)"):
            continue
        cells = []
        for d in durs:
            idx = [i for i, r in enumerate(rows) if r["duration"] == d]
            cells.append(f"{100 * np.mean(pr[idx] == y[idx]):.1f}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    for name in ("shipped", "cascade"):
        out.append(f"\n{name}, per set (accuracy %, n):\n")
        out.append("| set | " + " | ".join(f"{d:g} s" for d in durs) + " |")
        out.append("|---" * (len(durs) + 1) + "|")
        for s in sets:
            cells = []
            for d in durs:
                idx = [i for i, r in enumerate(rows) if r["duration"] == d and r["set"] == s]
                cells.append(f"{100 * np.mean(preds[name][idx] == y[idx]):.1f} ({len(idx)})" if idx else "—")
            out.append(f"| {s} | " + " | ".join(cells) + " |")
    # Confident-decision coverage for the CV "both" model: fraction decided at p ≥ t and accuracy among them.
    p = preds["LR both (p)"]
    out.append("\nLR both, confident decisions (max(p, 1−p) ≥ t): coverage % / accuracy %\n")
    out.append("| t | " + " | ".join(f"{d:g} s" for d in durs) + " |")
    out.append("|---" * (len(durs) + 1) + "|")
    for t in (0.9, 0.97, 0.99):
        cells = []
        for d in durs:
            idx = np.array([i for i, r in enumerate(rows) if r["duration"] == d])
            conf = idx[np.maximum(p[idx], 1 - p[idx]) >= t]
            acc = np.mean((p[conf] >= 0.5).astype(int) == y[conf]) if len(conf) else float("nan")
            cells.append(f"{100 * len(conf) / len(idx):.0f} / {100 * acc:.1f}")
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    # Adaptive policy (live captions): decide at the first duration whose decision is confident, else at the last.
    by_item = defaultdict(dict)
    for i, r in enumerate(rows):
        by_item[(r["set"], r["id"])][r["duration"]] = i
    out.append("\nLR both, adaptive: decide at the first of 1/2/3 s with max(p, 1−p) ≥ t, else at the longest available\n")
    out.append("| t | accuracy % | code-switch accuracy % | mean decision (s of speech) | decided at 1 s % |")
    out.append("|---|---|---|---|---|")
    for t in (0.8, 0.9, 0.97, 0.99):
        ok, n, cs_ok, cs_n, times, at1 = 0, 0, 0, 0, [], 0
        for key, ds in by_item.items():
            steps = [d for d in (1.0, 2.0, 3.0) if d in ds]
            if not steps:
                continue
            chosen = next((d for d in steps if max(p[ds[d]], 1 - p[ds[d]]) >= t), steps[-1])
            i = ds[chosen]
            good = int((p[i] >= 0.5) == y[i])
            ok += good
            n += 1
            times.append(chosen)
            at1 += chosen == 1.0
            if key[0].startswith("tts_codeswitch"):
                cs_ok += good
                cs_n += 1
        out.append(f"| {t} | {100 * ok / n:.1f} | {100 * cs_ok / max(cs_n, 1):.1f} | {np.mean(times):.2f} | {100 * at1 / n:.0f} |")
    out.append("\nLatency per decision (ms, p50 / p95): GigaAM, Parakeet, identifier (both concurrently)\n")
    for d in durs:
        sub = [r for r in rows if r["duration"] == d]
        q = lambda k: (np.percentile([r[k] for r in sub if r.get(k) is not None], 50),
                       np.percentile([r[k] for r in sub if r.get(k) is not None], 95))
        out.append(f"- {d:g} s: GigaAM {q('ruMs')[0]:.1f}/{q('ruMs')[1]:.1f}, Parakeet {q('enMs')[0]:.1f}/{q('enMs')[1]:.1f}, "
                   f"identify {q('decideMs')[0]:.1f}/{q('decideMs')[1]:.1f}")
    for d in durs:
        idx = [i for i, r in enumerate(rows) if r["duration"] == d]
        out.append(f"- cascade at {d:g} s: GigaAM alone decides {100 * np.mean(sure[idx]):.0f}% of clips")
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, y)
    out.append("\nFinal weights (LR both, all data): bias %.4f, w [%s]" % (m.intercept_[0], ", ".join(f"{w:.4f}" for w in m.coef_[0])))
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[:, :N], y)
    out.append("Final weights (LR GigaAM only, all data): bias %.4f, w [%s]" % (m.intercept_[0], ", ".join(f"{w:.4f}" for w in m.coef_[0])))
    out.append("features: " + ", ".join(f"ru.{n}" for n in NAMES) + ", " + ", ".join(f"en.{n}" for n in NAMES))
    errors = [(rows[i]["set"], rows[i]["id"], rows[i]["duration"], round(float(p[i]), 3)) for i in range(len(rows))
              if (p[i] >= 0.5) != y[i] and rows[i]["duration"] >= 1]
    out.append(f"\nLR both CV errors at ≥ 1 s ({len(errors)}): " + ", ".join(map(str, errors[:40])))
    text = "\n".join(out)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
