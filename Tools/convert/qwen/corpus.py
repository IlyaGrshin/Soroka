"""Build the RU+EN corpus sample for vocabulary trimming (total download <= ~300 MB).

    uv run corpus.py

Sources (downloaded into .cache/corpus/):
  * Helsinki-NLP/opus-100 en-ru train parquet (124 MB; 1M sentence pairs, subtitle-heavy)
  * OpenAssistant/oasst1 ready messages (34 MB; chat, RU/EN subset is used)
  * wikimedia/wikipedia 20231101.ru / .en, streamed via the datasets-server rows API (~40 MB each)
  * codeparrot/codeparrot-clean-valid streamed via the rows API (~15 MB of Python)
Writes .cache/corpus/{train,heldout}.jsonl  ({"src", "text"} per line); held-out = every 50th doc.
"""

import gzip
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

from common import CACHE

D = CACHE / "corpus"
ROWS = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split=train&offset={off}&length=100"


def rows(ds, cfg, offsets, field, max_chars):
    def get(off):
        url = ROWS.format(ds=ds, cfg=cfg, off=off)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return [x["row"][field][:max_chars] for x in json.load(r)["rows"]]
            except Exception as e:  # rate limits: back off
                time.sleep(2 + 3 * attempt)
        print("failed", url)
        return []
    with ThreadPoolExecutor(4) as ex:
        return [t for batch in ex.map(get, offsets) for t in batch]


def main():
    docs = []
    t = pq.read_table(D / "opus_enru.parquet").column("translation").to_pylist()
    random.seed(0)
    random.shuffle(t)
    # group sentences into pseudo-documents of 20 lines (dialogue-like)
    for lang in ("ru", "en"):
        lines = [x[lang] for x in t[:600_000]]
        docs += [(f"opus_{lang}", "\n".join(lines[i:i + 20])) for i in range(0, len(lines), 20)]
    with gzip.open(D / "oasst.jsonl.gz", "rt") as f:
        for line in f:
            m = json.loads(line)
            if m.get("lang") in ("ru", "en"):
                docs.append((f"oasst_{m['lang']}", m["text"]))
    # Wikipedia: ru has ~1.9M rows, en ~6.4M; sample spread-out offsets, 6 KB per article
    for cfg, total in (("20231101.ru", 1_900_000), ("20231101.en", 6_400_000)):
        offs = sorted(random.sample(range(0, total - 100, 100), 70))
        docs += [(f"wiki_{cfg[-2:]}", x) for x in rows("wikimedia/wikipedia", cfg, offs, "text", 6000)]
    offs = random.sample(range(0, 60_000, 100), 40)
    docs += [("code", x) for x in rows("codeparrot/codeparrot-clean-valid", "default", offs,
                                       "content", 4000)]
    random.shuffle(docs)
    n = {"train": 0, "heldout": 0}
    with open(D / "train.jsonl", "w") as ft, open(D / "heldout.jsonl", "w") as fh:
        for i, (src, text) in enumerate(docs):
            f, k = (fh, "heldout") if i % 50 == 0 else (ft, "train")
            f.write(json.dumps({"src": src, "text": text}, ensure_ascii=False) + "\n")
            n[k] += 1
    by = {}
    for s, x in docs:
        by[s] = by.get(s, 0) + len(x)
    print(n, {k: f"{v / 1e6:.1f}M chars" for k, v in sorted(by.items())})


if __name__ == "__main__":
    main()
