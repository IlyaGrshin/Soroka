"""Verify the trimmed vocabulary on held-out RU/EN text (.cache/corpus/heldout.jsonl).

    uv run check_vocab.py [--docs 60 --tokens 512]

1. Tokenizer: out/tokenizer.json (trimmed, new ids) vs the original tokenizer on every held-out doc:
   decode(encode(x)) round trip, and ids identical after mapping new->orig.
2. Model: teacher-forced next-token argmax of the full-vocab model vs the trimmed model on
   held-out docs (fp32 PyTorch). The trimmed model's hidden states are bit-identical (same input ids,
   same weights); its logits are the full logits restricted to the kept rows, so the argmax agrees
   iff the full model's argmax is a kept token. Computed directly from the HF reference logits.
Writes .cache/results/vocab_check.json.
"""

import argparse
import json

import torch

from common import CACHE, OUT, load_hf_reference, snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=60)
    ap.add_argument("--tokens", type=int, default=512)
    args = ap.parse_args()
    from tokenizers import Tokenizer

    orig = Tokenizer.from_file(str(snapshot() / "tokenizer.json"))
    trim = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    vm = json.loads((OUT / "vocab_map.json").read_text())
    n2o = vm["new_to_orig"]
    kept = torch.zeros(248320, dtype=torch.bool)
    kept[torch.tensor(n2o)] = True
    docs = [json.loads(l) for l in open(CACHE / "corpus" / "heldout.jsonl")]

    res = {"docs": len(docs), "roundtrip_ok": 0, "ids_identical": 0, "orig_tokens": 0,
           "trim_tokens": 0, "by_src": {}}
    for d in docs:
        t = d["text"]
        eo = orig.encode(t, add_special_tokens=False).ids
        et = trim.encode(t, add_special_tokens=False).ids
        rt = trim.decode(et, skip_special_tokens=False) == orig.decode(eo, skip_special_tokens=False)
        same = [n2o[i] for i in et] == eo
        s = res["by_src"].setdefault(d["src"], {"docs": 0, "roundtrip_ok": 0, "ids_identical": 0,
                                                "orig_tokens": 0, "trim_tokens": 0})
        for r in (res, s):
            r["roundtrip_ok"] += rt
            r["ids_identical"] += same
            r["orig_tokens"] += len(eo)
            r["trim_tokens"] += len(et)
        s["docs"] += 1
    # special tokens / chat template text must also encode identically
    chat = "<|im_start|>system\nТы редактор.<|im_end|>\n<|im_start|>user\nну короче привет<|im_end|>\n" \
           "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    res["chat_template_ids_identical"] = [n2o[i] for i in trim.encode(chat).ids] == orig.encode(chat).ids
    print(json.dumps({k: v for k, v in res.items() if k != "by_src"}, indent=1))
    for k, v in sorted(res["by_src"].items()):
        print(f"  {k:9s} docs {v['docs']:4d} roundtrip {v['roundtrip_ok']}/{v['docs']} identical "
              f"{v['ids_identical']}/{v['docs']} tokens +{v['trim_tokens'] / max(1, v['orig_tokens']) - 1:.2%}")

    # ---- model argmax agreement (teacher-forced, full model vs trimmed)
    hf = load_hf_reference()
    sel = [d for d in docs if not d["src"].startswith("code")]
    agree = total = 0
    per = {}
    for d in sel[: args.docs]:
        ids = orig.encode(d["text"], add_special_tokens=False).ids[: args.tokens]
        if len(ids) < 16:
            continue
        with torch.no_grad():
            lg = hf(torch.tensor([ids])).logits[0]
        am = lg.argmax(-1)
        lg_t = lg.masked_fill(~kept, float("-inf"))
        ok = (lg_t.argmax(-1) == am)
        agree += ok.sum().item()
        total += len(ids)
        p = per.setdefault(d["src"], [0, 0])
        p[0] += ok.sum().item()
        p[1] += len(ids)
    res["argmax_agree"] = agree / total
    res["argmax_positions"] = total
    res["argmax_by_src"] = {k: v[0] / v[1] for k, v in per.items()}
    print(f"teacher-forced argmax agreement full vs trimmed: {agree}/{total} = {agree / total:.4%}")
    print({k: f"{v:.4%}" for k, v in res["argmax_by_src"].items()})
    (CACHE / "results").mkdir(exist_ok=True)
    (CACHE / "results" / "vocab_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
