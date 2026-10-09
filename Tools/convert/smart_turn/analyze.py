"""Score perf-dictation runs (segments.jsonl + perf.json) for end-of-utterance commits.

    uv run --project coreml analyze.py --manifests <repo>/Bench/manifests <results root> [--examples]

Results root layout: <root>/<manifest stem>/<config>/<timestamp>-perf-dictation/{perf.json,segments.jsonl}.
Per (set, config):
  segs/item   segments per dictation (cut while held + tail at release)
  held cuts   segments cut while the key was held (turn = of them committed early by the detector)
  mid-cuts    held cuts that land inside a sentence. The concatenated segment words are aligned to the reference
              words (Levenshtein backtrace); a cut is fine if its aligned reference position (±1 word, digits are
              not spelled out by the ASR) is a boundary: end of an utterance (`ref_parts`) or a word followed by
              . ? ! in `ref_punct_text`. Cuts after the last reference word are fine.
  WER         concatenated transcript vs reference (normalized; digits not spelled out → inflated equally for
              all configs); Δbase = word edits vs the baseline transcript of the same item
  latency     dictation.speech_end_to_segment_ms P50/P95 (end of speech → segment text ready, held cuts)
  detector    dictation.turn_ms P50/P95 (front end + model per call, inside the pipeline)
"""

import argparse
import json
import re
from pathlib import Path


def normalize(text):
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def align(hyp, ref):
    """For each hyp prefix length i (0…len(hyp)): number of ref words consumed at that point of the alignment."""
    n, m = len(hyp), len(ref)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]))
    pos = [0] * (n + 1)
    i, j = n, m
    pos[n] = m
    while i > 0:
        if j > 0 and d[i][j] == d[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]):
            i, j = i - 1, j - 1
        elif j > 0 and d[i][j] == d[i][j - 1] + 1:
            j -= 1
            continue
        else:
            i -= 1
        pos[i] = j
    return pos


def boundaries(row):
    """Reference word positions after which a cut is correct."""
    out = set()
    if row.get("ref_parts"):
        total = 0
        for part in row["ref_parts"]:
            total += len(normalize(part))
            out.add(total)
    punct = row.get("ref_punct_text") or ""
    total = 0
    for token in punct.split():
        if normalize(token):
            total += len(normalize(token))
            if re.search(r"[.?!…]['\"»)]*$", token):
                out.add(total)
    return out


def score(manifest_path, run_dir):
    rows = {json.loads(l)["id"]: json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()}
    items = [json.loads(l) for l in (run_dir / "segments.jsonl").read_text().splitlines() if l.strip()]
    perf = json.loads((run_dir / "perf.json").read_text())["metrics"]
    s = {"items": len(items), "segs": 0, "cuts": 0, "mid": 0, "turn": 0, "err": 0, "words": 0, "texts": {},
         "mid_examples": []}
    for it in items:
        row = rows[it["id"]]
        ref = normalize(row["ref_text"])
        bounds = boundaries(row)
        words, ends = [], []
        for seg in it["segments"]:
            words += normalize(seg["text"])
            ends.append(len(words))
        pos = align(words, ref)
        s["segs"] += len(it["segments"])
        for seg, end in zip(it["segments"], ends):
            if seg["at_release"]:
                continue
            s["cuts"] += 1
            s["turn"] += seg["turn"]
            r = pos[end]
            if r >= len(ref) - 1 or any(r + k in bounds for k in (-1, 0, 1)):
                continue
            s["mid"] += 1
            s["mid_turn"] = s.get("mid_turn", 0) + seg["turn"]
            s["mid_examples"].append(f"{'turn ' if seg['turn'] else ''}" + f'{it["id"]}: «{seg["text"]}» | next: «{" ".join(ref[r:r + 4])}…»')
        s["err"] += edits(normalize(it["text"]), ref)
        s["words"] += len(ref)
        s["texts"][it["id"]] = normalize(it["text"])
    lat = perf.get("dictation.speech_end_to_segment_ms", {})
    turn = perf.get("dictation.turn_ms", {})
    s.update(lat_p50=lat.get("p50"), lat_p95=lat.get("p95"), turn_ms=turn.get("p50"), turn_p95=turn.get("p95"))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", type=Path, required=True)
    ap.add_argument("root", type=Path)
    ap.add_argument("--examples", action="store_true")
    args = ap.parse_args()
    for set_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        manifest = args.manifests / f"{set_dir.name}.jsonl"
        results = {}
        for config_dir in sorted(p for p in set_dir.iterdir() if p.is_dir()):
            runs = sorted(config_dir.glob("*-perf-dictation"))
            if runs and (runs[-1] / "segments.jsonl").exists():
                results[config_dir.name] = score(manifest, runs[-1])
        if not results:
            continue
        base = results.get("baseline")
        print(f"\n### {set_dir.name}\n")
        print("| config | segs/item | held cuts (turn) | mid-cuts | WER % | Δbase words | "
              "speech end → text P50/P95 ms | detector ms P50/P95 |")
        print("|---|---|---|---|---|---|---|---|")
        for name, s in results.items():
            dbase = sum(edits(s["texts"][k], base["texts"][k]) for k in s["texts"] if k in base["texts"]) if base else 0
            f0 = lambda v: "–" if v is None else f"{v:.0f}"
            f1 = lambda v: "–" if v is None else f"{v:.1f}"
            print(f"| {name} | {s['segs'] / s['items']:.2f} | {s['cuts']} ({s['turn']}) | {s['mid']} | "
                  f"{100 * s['err'] / s['words']:.2f} | {dbase} | {f0(s['lat_p50'])} / {f0(s['lat_p95'])} | "
                  f"{f1(s['turn_ms'])} / {f1(s['turn_p95'])} |")
        if args.examples:
            for name, s in results.items():
                for e in s["mid_examples"]:
                    print(f"  [{name}] mid-cut {e}")


if __name__ == "__main__":
    main()
