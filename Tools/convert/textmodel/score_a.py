"""Scores runs/A_*.jsonl -> prints markdown table, writes runs/A_diffs_<tag>.txt for spot-checks."""
import json, re, sys, glob, statistics
from difflib import SequenceMatcher
from pathlib import Path
HERE = Path(__file__).resolve().parent
FILLERS = {"ну", "вот", "короче", "типа", "как", "бы", "это", "самое", "то", "есть", "э", "ээ", "эээ", "э-э", "эм",
           "ммм", "нет", "ой", "извини", "извините"}


def words(s):
    return re.findall(r"[\w-]+", s.lower().replace("ё", "е"))


def loose(s):
    return " ".join(words(s))


def sim(a, b):
    return SequenceMatcher(None, a, b).ratio()


def meaning_change(src, gold, out):
    """dropped: content word kept by gold and present in src, absent from out with no near-form (sim>=.75) in out.
    invented: out word absent from gold and src, with no near-form in gold/src.
    Both ignore pure filler words. Near-forms are reported as 'form' diffs (not meaning)."""
    g, o, s = words(gold), words(out), words(src)
    near = lambda w, ws: w in ws or any(sim(w, x) >= .75 for x in ws)
    # only words the speaker actually said (present in src) and gold keeps count as "dropped"
    dropped = [w for w in g if w not in FILLERS and near(w, s) and not near(w, o)]
    invented = [w for w in o if w not in g and w not in s and w not in FILLERS
                and not any(sim(w, x) >= .75 for x in g + s)]
    # negation flip check
    if g.count("не") != o.count("не"):
        dropped.append("<не>") if g.count("не") > o.count("не") else invented.append("<не>")
    return dropped, invented


def score(path):
    rows = [json.loads(l) for l in open(path)]
    tag = Path(path).stem[2:]
    n = len(rows)
    ok = lambda r: r["output"] == r["gold"] or r["output"] in r.get("alts", [])
    okl = lambda r: loose(r["output"]) == loose(r["gold"]) or any(loose(r["output"]) == loose(a) for a in r.get("alts", []))
    clean = [r for r in rows if r["cat"] == "clean"]
    dirty = [r for r in rows if r["cat"] != "clean"]
    mc, lines = 0, []
    bycat = {}
    for r in rows:
        d, i = meaning_change(r["input"], r["gold"], r["output"])
        r["mc"] = bool(d or i)
        mc += r["mc"]
        bycat.setdefault(r["cat"], []).append(ok(r))
        if not ok(r):
            lines.append(f"[{r['id']} {r['cat']}]{' MEANING' if r['mc'] else ''} {d or ''} {i or ''}\n  in : {r['input']}\n  gold: {r['gold']}\n  out: {r['output']}\n  raw: {r.get('raw','')[:300]!r}\n")
    (HERE / f"runs/A_diffs_{tag}.txt").write_text("\n".join(lines))
    res = dict(tag=tag, n=n, exact=sum(map(ok, rows)), loose=sum(map(okl, rows)),
               clean_ok=sum(map(ok, clean)), n_clean=len(clean), dirty_ok=sum(map(ok, dirty)), n_dirty=len(dirty),
               mc=mc, invalid=sum(not r["valid"] for r in rows),
               tok=statistics.mean(r["n_out"] for r in rows), sec=statistics.median(r["sec"] for r in rows),
               bycat={k: f"{sum(v)}/{len(v)}" for k, v in bycat.items()},
               old20=sum(ok(r) for r in rows if r["id"].startswith("old")))
    return res


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob(str(HERE / "runs/A_*.jsonl")))
    print("| run | exact | exact % | loose (ё/punct/case) | clean unchanged | dirty fixed | old-20 | meaning changes | invalid JSON | mean out tok | median s/item |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    allres = []
    for p in paths:
        r = score(p)
        allres.append(r)
        print(f"| {r['tag']} | {r['exact']}/{r['n']} | {100*r['exact']/r['n']:.0f}% | {r['loose']}/{r['n']} | {r['clean_ok']}/{r['n_clean']} | "
              f"{r['dirty_ok']}/{r['n_dirty']} | {r['old20']}/20 | {r['mc']} | {r['invalid']} | {r['tok']:.1f} | {r['sec']:.2f} |")
    print()
    cats = sorted({c for r in allres for c in r["bycat"]})
    print("| run | " + " | ".join(cats) + " |")
    print("|---|" + "---|" * len(cats))
    for r in allres:
        print(f"| {r['tag']} | " + " | ".join(r["bycat"].get(c, "-") for c in cats) + " |")
