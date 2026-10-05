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

NAMES = ["emit_logp", "max_p", "blank_p", "entropy", "unsure"]


def stats_features(s):
    # Same as LanguageIdentifier.features (Swift).
    if not s or s["steps"] == 0:
        return [-3, 0.5, 1, 1, 1]
    emitted = s["emitted"]
    return [s["sumEmitLogProb"] / emitted if emitted else -3, s["sumMaxProb"] / s["steps"], s["sumBlankProb"] / s["steps"],
            s["sumEntropy"] / s["steps"], s["unsureEmissions"] / emitted if emitted else 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--md")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.features) if l.strip()]
    X = np.array([stats_features(r.get("ru")) + stats_features(r.get("en")) for r in rows])
    y = np.array([1 if r["lang"] == "ru" else 0 for r in rows])
    groups = np.array([hash((r["set"], r["id"])) for r in rows])
    sets = sorted({r["set"] for r in rows})
    durs = sorted({r["duration"] for r in rows})
    preds = {}
    preds["shipped"] = np.array([1 if r.get("decision") == "ru" else 0 for r in rows])
    preds["rule: emit logp"] = (X[:, 0] > X[:, 5]).astype(int)
    for name, cols in (("LR GigaAM only", slice(0, 5)), ("LR Parakeet only", slice(5, 10)), ("LR both", slice(0, 10))):
        p = np.zeros(len(rows))
        for tr, te in GroupKFold(5).split(X, y, groups):
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[tr][:, cols], y[tr])
            p[te] = m.predict_proba(X[te][:, cols])[:, 1]
        preds[name] = (p >= 0.5).astype(int)
        preds[name + " (p)"] = p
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
    for name in ("shipped", "LR both"):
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
    out.append("\nLatency per decision (ms, p50 / p95): GigaAM, Parakeet, identifier (both concurrently)\n")
    for d in durs:
        sub = [r for r in rows if r["duration"] == d]
        q = lambda k: (np.percentile([r[k] for r in sub if r.get(k) is not None], 50),
                       np.percentile([r[k] for r in sub if r.get(k) is not None], 95))
        out.append(f"- {d:g} s: GigaAM {q('ruMs')[0]:.1f}/{q('ruMs')[1]:.1f}, Parakeet {q('enMs')[0]:.1f}/{q('enMs')[1]:.1f}, "
                   f"identify {q('decideMs')[0]:.1f}/{q('decideMs')[1]:.1f}")
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, y)
    out.append("\nFinal weights (LR both, all data): bias %.4f, w [%s]" % (m.intercept_[0], ", ".join(f"{w:.4f}" for w in m.coef_[0])))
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
