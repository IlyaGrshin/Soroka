"""GPTQ for the int4 per-block-32 weights (plain RTN int4 is unusable on Qwen3.5: argmax agreement
~73 %, see RESULTS.md).

    uv run gptq.py [--seqs 128 --len 256]       -> .cache/gptq_int4.pt

Weights are quantized on exactly the grid coreai-opt's `w4_per_block(32)` symmetric int4 uses
(torchao: scale = range / 7.5, q = clamp(round(w / scale), -8, 7)); the per-block ranges are saved
so export.py can hand them to the quantizer (custom range calculator) and the Core AI constants
reproduce the GPTQ integers exactly. Sequential: each decoder layer's Hessians are collected with
the already-quantized earlier layers in place.
"""

import argparse
import json
import random
import time

import torch

from common import CACHE, OUT, build_step, cache_shapes, load_kept, load_text_state_dict, text_config

BLOCK = 32
QMIN, QMAX = -8, 7
DENOM = (QMAX - QMIN) / 2          # 7.5


def quant_rtn(w, r):
    s = (r / DENOM).clamp(min=1e-10)
    return torch.clamp(torch.round(w / s), QMIN, QMAX) * s


def best_range(w):
    """Per-row range for one block [out, 32]: absmax shrunk by the MSE-best factor."""
    amax = w.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    best, best_err = amax, None
    for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        r = amax * f
        err = (quant_rtn(w, r) - w).pow(2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best = err, r
        else:
            m = err < best_err
            best = torch.where(m, r, best)
            best_err = torch.where(m, err, best_err)
    return best


def gptq(W, H, damp=0.01):
    """W [out, in] fp32, H [in, in]. Returns (Wq, ranges [out, in/BLOCK])."""
    W = W.clone().double()
    H = H.clone().double()
    n = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    ranges = torch.zeros(W.shape[0], n // BLOCK, dtype=W.dtype)
    B = 128
    for i1 in range(0, n, B):
        i2 = min(i1 + B, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % BLOCK == 0:
                r = best_range(W1[:, i:i + BLOCK])           # B is a multiple of BLOCK
                ranges[:, col // BLOCK] = r[:, 0]
            r = ranges[:, col // BLOCK]
            w = W1[:, i]
            q = quant_rtn(w, r)
            Q[:, col] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q.float(), ranges.float()


def calib_batches(n_seqs, length, kept):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    random.seed(1)
    docs = [json.loads(l) for l in open(CACHE / "corpus" / "train.jsonl")]
    random.shuffle(docs)
    seqs, by = [], {}
    for d in docs:
        if d["src"] == "code" and by.get("code", 0) >= n_seqs // 16:
            continue
        ids = tok.encode(d["text"]).ids
        if len(ids) >= length:
            seqs.append(ids[:length])
            by[d["src"]] = by.get(d["src"], 0) + 1
        if len(seqs) == n_seqs:
            break
    print("calibration sources", by)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=128)
    ap.add_argument("--len", type=int, default=256)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    c = text_config()
    kept = load_kept()
    sd = load_text_state_dict()
    m = build_step(sd, c, kept, args.len, False, True)   # last-token head only (cheap)
    seqs = calib_batches(args.seqs, args.len, kept)
    z = {k: torch.zeros(v) for k, v in cache_shapes(c).items()}
    pos = torch.arange(args.len, dtype=torch.int32)[None]
    ranges = {}
    t0 = time.time()
    for li, layer in enumerate(m.layers):
        lins = {n: mod for n, mod in layer.named_modules() if isinstance(mod, torch.nn.Linear)}
        H = {n: torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64) for n, mod in lins.items()}
        hooks = []
        for n, mod in lins.items():
            def hook(mod, inp, n=n):
                x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                H[n] += x.T @ x
            hooks.append(mod.register_forward_pre_hook(hook))
        # run only up to (and including) this layer: truncate the layer list temporarily
        full = m.layers
        m.layers = torch.nn.ModuleList(list(full)[: li + 1])
        for s in seqs:
            m(torch.tensor([s], dtype=torch.int32), pos, *z.values())
        m.layers = full
        for h in hooks:
            h.remove()
        for n, mod in lins.items():
            Q, r = gptq(mod.weight.data.float(), H[n])
            mod.weight.data.copy_(Q)
            ranges[f"layers.{li}.{n}"] = r
        print(f"layer {li} done ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"weights": {k: v for k, v in m.state_dict().items()
                            if k.endswith(".weight") and k.removesuffix(".weight") in ranges},
                "ranges": ranges, "seqs": args.seqs, "len": args.len}, CACHE / "gptq_int4.pt")
    print("saved", CACHE / "gptq_int4.pt", len(ranges), "linears")


if __name__ == "__main__":
    main()
