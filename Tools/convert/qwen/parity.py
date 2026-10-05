"""Parity, task quality and timings for the exported asset.

    uv run parity.py [--variant int8] [--units cpu gpu]

Driver (this process, PyTorch only):
  * references: fp32 trimmed model ("fp32") and the same model with the asset's dequantized
    weights ("q-torch": isolates conversion error from quantization error)
  * teacher-forced logits on 6 held-out RU/EN docs x 256 tokens, greedy continuations of 10 prompts,
    and the cleanup task with the fp32 model (quality ceiling)
Worker (subprocess per compute unit, Core AI): the same checks + cleanup task + meeting summary +
timings. GPU is attempted once; a crash is recorded, not retried.
Results: .cache/results/parity_<variant>_<units>.json and refs_<variant>.json.
"""

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time

import numpy as np

from common import CACHE, OUT, STEM
from tasks import (CLEANUP, CLEANUP_SYSTEM, GREEDY_PROMPTS, MEETING, SUMMARY_SYSTEM, SUMMARY_USER,
                   apply_edits, meaning_changed, parse_edits)

RES = CACHE / "results"
TF_DOCS, TF_LEN, GREEDY_MAX = 6, 256, 40
STOP = ("<|im_end|>", "<|endoftext|>")


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(OUT / "tokenizer.json"))


def chat_ids(tok, system, user):
    from common import chat_prompt, load_tokenizer
    text = chat_prompt(load_tokenizer(), system, user)
    return tok.encode(text, add_special_tokens=False).ids


def tf_docs(tok):
    docs = [json.loads(l) for l in open(CACHE / "corpus" / "heldout.jsonl")]
    out = []
    for src in ("wiki_ru", "wiki_en", "opus_ru", "oasst_en", "oasst_ru", "opus_en"):
        for d in docs:
            if d["src"] == src:
                ids = tok.encode(d["text"]).ids
                if len(ids) >= TF_LEN:
                    out.append(ids[:TF_LEN])
                    break
    return out[:TF_DOCS]


def repetition(ids, n=8):
    """Recommended repetition guard: stop if the last n tokens already occurred as an n-gram."""
    if len(ids) < 2 * n:
        return False
    tail = tuple(ids[-n:])
    return any(tuple(ids[i:i + n]) == tail for i in range(len(ids) - n))


# ------------------------------------------------------------------ PyTorch references
class TorchRunner:
    def __init__(self, model_fn):
        import torch
        from common import cache_shapes, text_config
        self.torch = torch
        self.c = text_config()
        self.models = {}
        self.model_fn = model_fn
        self.shapes = cache_shapes(self.c)

    def model(self, n, all_logits, padded):
        # one module, re-targeted per call (QwenStep only reads n/all_logits/padded in forward)
        if "m" not in self.models:
            self.models["m"] = self.model_fn(n, all_logits, padded)
        m = self.models["m"]
        m.n, m.all_logits, m.padded = n, all_logits, padded
        return m

    def reset(self):
        t = self.torch
        self.st = {k: t.zeros(v) for k, v in self.shapes.items()}
        self.pos = 0

    def step(self, toks, n, all_logits, padded):
        t = self.torch
        m = self.model(n, all_logits, padded)
        k = len(toks)
        ii = t.zeros(1, n, dtype=t.int32)
        ii[0, :k] = t.tensor(toks)
        pp = t.full((1, n), -1, dtype=t.int32)
        pp[0, :k] = t.arange(self.pos, self.pos + k)
        with t.no_grad():
            o = m(ii, pp, *self.st.values())
        p = self.pos
        self.st["k_cache"][:, :, p:p + k] = o[1][:, :, :k]
        self.st["v_cache"][:, :, p:p + k] = o[2][:, :, :k]
        self.st["conv_state"], self.st["rec_state"] = o[3], o[4]
        self.pos += k
        return o[0][0].numpy()

    def prefill(self, toks):
        i, lg = 0, None
        while i < len(toks):
            piece = toks[i:i + 1024]
            lg = self.step(piece, 1024 if len(piece) > 256 else 256, False, True)
            i += len(piece)
        return lg[-1]

    def generate(self, prompt, max_new, stop_ids):
        self.reset()
        lg = self.prefill(prompt)
        out = []
        for _ in range(max_new):
            nxt = int(np.argmax(lg))
            out.append(nxt)
            if nxt in stop_ids or repetition(out):
                break
            lg = self.step([nxt], 1, True, False)[0]
        return out


def build_refs(variant):
    import torch
    from common import build_step, load_kept, load_text_state_dict, text_config
    import export as E
    c, kept = text_config(), load_kept()
    sd = load_text_state_dict()
    fp32 = lambda n, a, p: build_step(sd, c, kept, n, a, p)
    # dequantized copy of the asset's weights in a plain fp32 model
    qm = E.quantize(build_step(sd, c, kept, 1, True, False), variant, c)
    deq = {}
    for name, mod in qm.named_modules():
        if hasattr(mod, "parametrizations"):
            deq[name] = mod.weight.detach().float().clone()

    def qtorch(n, a, p):
        m = build_step(sd, c, kept, n, a, p)
        with torch.no_grad():
            for name, w in deq.items():
                m.get_submodule(name).weight.copy_(w)
        return m

    tok = tokenizer()
    stop_ids = [tok.token_to_id(s) for s in STOP]
    refs = {"tf": {}, "greedy": {}, "cleanup_fp32": []}
    docs = tf_docs(tok)
    refs["tf_docs"] = docs
    for label, fn in (("fp32", fp32), ("q-torch", qtorch)):
        r = TorchRunner(fn)
        refs["tf"][label] = []
        for d in docs:
            r.reset()
            refs["tf"][label].append(np.argmax(r.step(d, TF_LEN, True, False), -1).tolist())
        refs["greedy"][label] = [r.generate(chat_ids(tok, None, p), GREEDY_MAX, stop_ids)
                                 for p in GREEDY_PROMPTS]
        print(f"[refs] {label} done", flush=True)
        if label == "fp32":
            for src, ref in CLEANUP:
                out = r.generate(chat_ids(tok, CLEANUP_SYSTEM, "Текст: " + src), 96, stop_ids)
                refs["cleanup_fp32"].append(tok.decode([t for t in out if t not in stop_ids]))
        del r
    refs["tf_logits_q"] = None
    return refs


# ------------------------------------------------------------------ Core AI worker
async def worker(variant, units, out_path):
    from rt import Model, log
    refs = json.loads((RES / f"refs_{variant}.json").read_text())
    tok = tokenizer()
    stop_ids = [tok.token_to_id(s) for s in STOP]
    res = {"variant": variant, "units": units}
    fns = ["decode", "verify", "prefill_64", "prefill_256", "prefill_1024"]
    log(f"loading {units}")
    t0 = time.perf_counter()
    m = await Model.load(OUT / f"{STEM}_{variant}.aimodel", units, fns)
    res["load_s"] = time.perf_counter() - t0
    log(f"loaded in {res['load_s']:.1f}s")

    def save():
        out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    # --- teacher-forced (verify chain: 8 tokens per call, all-position logits)
    agree = {k: 0 for k in refs["tf"]}
    total = 0
    for di, d in enumerate(refs["tf_docs"]):
        m.reset()
        am = []
        for i in range(0, TF_LEN, 8):
            am += np.argmax(await m.step("verify", d[i:i + 8]), -1).tolist()
        for k in refs["tf"]:
            agree[k] += sum(int(a == b) for a, b in zip(am, refs["tf"][k][di]))
        total += len(am)
    res["tf_positions"] = total
    res["tf_argmax_agree"] = {k: v / total for k, v in agree.items()}
    log(f"teacher-forced agree {res['tf_argmax_agree']}")
    save()

    # --- greedy
    async def generate(prompt, max_new, timing=None):
        m.reset()
        t0 = time.perf_counter()
        c0 = m.call_s
        lg = await m.prefill(prompt, (64, 256, 1024))
        ttft = time.perf_counter() - t0
        out, steps = [], []
        for _ in range(max_new):
            nxt = int(np.argmax(lg))
            out.append(nxt)
            if nxt in stop_ids or repetition(out):
                break
            t1 = time.perf_counter()
            lg = (await m.step("decode", [nxt]))[0]
            steps.append(time.perf_counter() - t1)
        if timing is not None:
            timing.append({"prompt": len(prompt), "new": len(out), "ttft_s": ttft,
                           "total_s": time.perf_counter() - t0, "decode_steps_s": steps})
        return out

    gt = []
    greedy = [await generate(chat_ids(tok, None, p), GREEDY_MAX, gt) for p in GREEDY_PROMPTS]
    res["greedy"] = {}
    for k, refl in refs["greedy"].items():
        eq = [a == b for a, b in zip(greedy, refl)]
        first = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                 for a, b in zip(greedy, refl)]
        res["greedy"][k] = {"equal": sum(eq), "n": len(eq), "first_diverge": first}
    res["greedy_text"] = [tok.decode([t for t in g if t not in stop_ids]) for g in greedy]
    dsteps = [s for t in gt for s in t["decode_steps_s"]]
    res["decode_step_ms_median"] = 1000 * statistics.median(dsteps)
    log(f"greedy {res['greedy']}  decode {res['decode_step_ms_median']:.1f} ms")
    save()

    # --- cleanup task
    ct, rows = [], []
    for (src, ref), fp32_text in zip(CLEANUP, refs["cleanup_fp32"]):
        prompt = chat_ids(tok, CLEANUP_SYSTEM, "Текст: " + src)
        out = await generate(prompt, 96, ct)
        text = tok.decode([t for t in out if t not in stop_ids])
        row = {"src": src, "ref": ref or src, "raw": text}
        for tag, raw in (("coreai", text), ("fp32", fp32_text)):
            edits = parse_edits(raw)
            applied = apply_edits(src, edits) if edits is not None else src
            changed, missing, invented = meaning_changed(src, ref or src, applied)
            row[tag] = {"valid_json": edits is not None, "applied": applied,
                        "exact": applied.strip() == (ref or src),
                        "meaning_changed": changed, "missing": missing, "invented": invented}
        rows.append(row)
    res["cleanup"] = rows
    for tag in ("coreai", "fp32"):
        res[f"cleanup_{tag}"] = {
            "exact": sum(r[tag]["exact"] for r in rows),
            "valid_json": sum(r[tag]["valid_json"] for r in rows),
            "meaning_changed": sum(r[tag]["meaning_changed"] for r in rows),
            "unchanged_cases_kept": sum(r[tag]["exact"] for r, (s, ref) in zip(rows, CLEANUP)
                                        if ref is None),
            "n": len(rows)}
    res["cleanup_latency"] = {
        "prompt_tokens_median": statistics.median(t["prompt"] for t in ct),
        "output_tokens_median": statistics.median(t["new"] for t in ct),
        "ttft_ms_median": 1000 * statistics.median(t["ttft_s"] for t in ct),
        "e2e_ms_median": 1000 * statistics.median(t["total_s"] for t in ct),
        "e2e_ms_max": 1000 * max(t["total_s"] for t in ct)}
    log(f"cleanup {res['cleanup_coreai']} latency {res['cleanup_latency']}")
    save()

    # --- prefill timings
    rng = np.random.default_rng(0)
    for n, fn in ((256, "prefill_256"), (2048, "prefill_1024")):
        ts, cs = [], []
        for _ in range(3):
            m.reset()
            toks = rng.integers(300, 70000, n).tolist()
            c0, t0 = m.call_s, time.perf_counter()
            for i in range(0, n, 1024 if n > 256 else 256):
                await m.step(fn, toks[i:i + (1024 if n > 256 else 256)])
            ts.append(time.perf_counter() - t0)
            cs.append(m.call_s - c0)
        res[f"prefill_{n}"] = {"tok_s_wall": n / statistics.median(ts),
                               "tok_s_core": n / statistics.median(cs),
                               "ms_wall": 1000 * statistics.median(ts)}
    log(f"prefill {res['prefill_256']} {res['prefill_2048']}")
    save()

    # --- meeting summary
    prompt = chat_ids(tok, SUMMARY_SYSTEM, SUMMARY_USER + MEETING)
    st = []
    out = await generate(prompt, 300, st)
    res["summary"] = {"prompt_tokens": len(prompt), "new_tokens": len(out),
                      "ttft_s": st[0]["ttft_s"], "total_s": st[0]["total_s"],
                      "text": tok.decode([t for t in out if t not in stop_ids])}
    log(f"summary {len(prompt)} -> {len(out)} tokens in {st[0]['total_s']:.1f}s")
    res["done"] = True
    save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="int8")
    ap.add_argument("--units", nargs="+", default=["cpu"])
    ap.add_argument("--worker", nargs=2, metavar=("UNITS", "OUT"))
    args = ap.parse_args()
    if args.worker:
        from pathlib import Path
        asyncio.run(worker(args.variant, args.worker[0], Path(args.worker[1])))
        return
    RES.mkdir(exist_ok=True)
    rp = RES / f"refs_{args.variant}.json"
    if not rp.exists():
        rp.write_text(json.dumps(build_refs(args.variant), ensure_ascii=False))
    for u in args.units:
        out = RES / f"parity_{args.variant}_{u}.json"
        p = subprocess.run([sys.executable, __file__, "--variant", args.variant,
                            "--worker", u, str(out)])
        print(f"[{u}] worker exit code {p.returncode}", flush=True)
        if p.returncode != 0:
            r = json.loads(out.read_text()) if out.exists() else {"units": u}
            r["crash"] = f"exit code {p.returncode}"
            out.write_text(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
