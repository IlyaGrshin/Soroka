"""Trim the Qwen3.5 vocabulary (248,320 rows) to the tokens needed for Russian + English.

    uv run trim_vocab.py [--min-count 10]

Kept set = (a) all 33 added/special tokens, (b) the 256 single-byte tokens (byte-level BPE, so
every string stays encodable), (c) every token that encodes pure Russian Cyrillic text
(optionally with a leading space), (d) every single-character ASCII / Latin-1 / general punctuation /
currency token, (e) every token seen >= min-count times when tokenizing the RU+EN corpus
(.cache/corpus/train.jsonl), then (f) closed under BPE merge ancestry: if a token is kept, the two
parts of the merge that creates it are kept too. (f) guarantees that any text whose original
tokenization uses only kept tokens is tokenized *identically* by the trimmed tokenizer, and that all
other text still round-trips (it just falls back to shorter pieces).

Writes:
  out/vocab_map.json   {"new_to_orig": [...], "special": {...}, ...}   (new_id -> original_id)
  out/tokenizer.json   HF tokenizers file with remapped ids (vocab, merges, added tokens) -- usable
                       directly from swift-transformers / tokenizers; ids are the model's ids.
  out/tokenizer_config.json, out/chat_template.jinja
"""

import argparse
import json
import re
from collections import Counter

from common import OUT, CACHE, snapshot


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


RU = re.compile(r"\s?[а-яА-ЯёЁ]+")
SINGLE = re.compile(r"[\s\x20-\x7e -ÿ‐-⁯₠-₿№™←-⇿−]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=10)
    args = ap.parse_args()
    from tokenizers import Tokenizer

    snap = snapshot()
    tj = json.loads((snap / "tokenizer.json").read_text())
    vocab = tj["model"]["vocab"]                       # str -> id
    inv = {i: s for s, i in vocab.items()}
    merges = tj["model"]["merges"]
    parents = {}
    for mg in merges:
        a, b = mg.split(" ") if isinstance(mg, str) else mg
        parents[a + b] = (a, b)
    dec = byte_decoder()
    # tokenizer_config.json declares 7 more special tokens (audio/tts, ids 248070-248076) that
    # transformers adds at load time; carry them into tokenizer.json so both views agree.
    tc = json.loads((snap / "tokenizer_config.json").read_text())
    have = {a["id"] for a in tj["added_tokens"]}
    for k, v in sorted(tc["added_tokens_decoder"].items(), key=lambda kv: int(kv[0])):
        if int(k) not in have:
            tj["added_tokens"].append({"id": int(k), "content": v["content"],
                                       "single_word": v["single_word"], "lstrip": v["lstrip"],
                                       "rstrip": v["rstrip"], "normalized": v["normalized"],
                                       "special": v["special"]})

    def text_of(s):
        try:
            return bytes(dec[ch] for ch in s).decode("utf-8")
        except UnicodeDecodeError:
            return None

    kept = set()
    why = Counter()
    for a in tj["added_tokens"]:
        kept.add(a["id"])
    why["special"] = len(tj["added_tokens"])
    for s, i in vocab.items():
        if len(s) == 1:                                  # 256 byte tokens
            kept.add(i)
            why["byte"] += 1
            continue
        t = text_of(s)
        if t is None:
            continue
        if RU.fullmatch(t):
            kept.add(i)
            why["ru_rule"] += 1
        elif len(t) == 1 and SINGLE.fullmatch(t):
            kept.add(i)
            why["char_rule"] += 1

    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    cnt = Counter()
    batch = []
    n_docs = 0
    with open(CACHE / "corpus" / "train.jsonl") as f:
        for line in f:
            batch.append(json.loads(line)["text"])
            if len(batch) == 2000:
                for e in tok.encode_batch(batch, add_special_tokens=False):
                    cnt.update(e.ids)
                n_docs += len(batch)
                batch = []
    for e in tok.encode_batch(batch, add_special_tokens=False):
        cnt.update(e.ids)
    total = sum(cnt.values())
    freq = {i for i, c in cnt.items() if c >= args.min_count}
    why["corpus_new"] = len(freq - kept)
    kept |= freq

    # merge-ancestry closure
    stack = [inv[i] for i in kept if i in inv]
    before = len(kept)
    while stack:
        s = stack.pop()
        if s in parents:
            for p in parents[s]:
                pid = vocab[p]
                if pid not in kept:
                    kept.add(pid)
                    stack.append(p)
    why["closure"] = len(kept) - before

    new_to_orig = sorted(kept)
    o2n = {o: n for n, o in enumerate(new_to_orig)}
    covered = sum(c for i, c in cnt.items() if i in kept)
    print(f"kept {len(new_to_orig)} / {len(vocab) + len(tj['added_tokens'])}  reasons {dict(why)}")
    print(f"corpus tokens {total:,}; covered by kept set {covered / total:.5%}")

    # ---- trimmed tokenizer.json (ids remapped)
    t2 = json.loads(json.dumps(tj))
    t2["model"]["vocab"] = {s: o2n[i] for s, i in vocab.items() if i in o2n}
    t2["model"]["merges"] = [mg for mg in merges
                             if vocab["".join(mg.split(" ") if isinstance(mg, str) else mg)] in o2n]
    for a in t2["added_tokens"]:
        a["id"] = o2n[a["id"]]
    OUT.mkdir(exist_ok=True)
    (OUT / "tokenizer.json").write_text(json.dumps(t2, ensure_ascii=False))
    tc["added_tokens_decoder"] = {str(o2n[int(k)]): v for k, v in tc["added_tokens_decoder"].items()}
    (OUT / "tokenizer_config.json").write_text(json.dumps(tc, indent=1, ensure_ascii=False))
    (OUT / "chat_template.jinja").write_text((snap / "chat_template.jinja").read_text())
    special = {a["content"]: o2n[a["id"]] for a in tj["added_tokens"]}
    (OUT / "vocab_map.json").write_text(json.dumps({
        "description": "new_to_orig[new_id] = original Qwen3.5 token id. The exported model and "
                       "out/tokenizer.json both use NEW ids; the original tokenizer + this map is "
                       "equivalent for RU/EN text.",
        "source": "Qwen/Qwen3.5-0.8B tokenizer.json",
        "orig_vocab_rows": 248320,
        "new_vocab": len(new_to_orig),
        "min_count": args.min_count,
        "corpus_docs": n_docs,
        "corpus_tokens": total,
        "corpus_coverage": covered / total,
        "reasons": dict(why),
        "special": special,
        "new_to_orig": new_to_orig,
    }, ensure_ascii=False))
    print("wrote", OUT / "vocab_map.json", OUT / "tokenizer.json")


if __name__ == "__main__":
    main()
