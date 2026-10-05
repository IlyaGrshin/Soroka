"""Offline: apply a gold-free safety guard to stored outputs and fall back when it trips.
Guard rejects an output if (a) the count of "не"/"ни" changes, or (b) some non-filler input word has no
near-form in the output (also accepting merges: the word is a substring of an output word), or (c) a digit
appears that was not in the input. Fallback = rules-only output for that item. Writes runs/A_<tag>+guard.jsonl."""
import json, re, sys
from pathlib import Path
from score_a import words, sim, FILLERS
HERE = Path(__file__).resolve().parent


def trips(src, out):
    s, o = words(src), words(out)
    if s.count("не") != o.count("не") or s.count("ни") > o.count("ни") + sum(w.startswith("ни") for w in o):
        return True
    if re.search(r"\d", out) and not re.search(r"\d", src):
        return True
    for w in s:
        if w in FILLERS or w in o:
            continue
        if any(sim(w, x) >= .7 or w in x for x in o):
            continue
        return True
    return False


rules = {json.loads(l)["id"]: json.loads(l)["output"] for l in open(HERE / "runs/A_rules.jsonl")}
for tag in sys.argv[1:]:
    rows = [json.loads(l) for l in open(HERE / f"runs/A_{tag}.jsonl")]
    n = 0
    for r in rows:
        if r["output"] != r["input"] and trips(r["input"], r["output"]):
            r["output"], n = rules[r["id"]], n + 1
    (HERE / f"runs/A_{tag}+guard.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(tag, "guard tripped on", n)
