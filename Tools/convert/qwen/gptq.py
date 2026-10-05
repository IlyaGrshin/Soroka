"""GPTQ for the int4 per-block-32 weights (plain RTN int4 is unusable on Qwen3.5: argmax agreement
~73 %, see RESULTS.md).

    uv run gptq.py [--seqs 128 --len 256]       -> .cache/gptq_int4.pt, .cache/results/gptq.json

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

from common import CACHE, CTX, OUT, build_step, cache_shapes, load_kept, load_text_state_dict, rms, text_config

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
    if not torch.isfinite(H).all():
        raise FloatingPointError("non-finite Hessian")
    H0 = H
    for d in (damp, 0.03, 0.1, 0.3):
        try:
            H = H0 + d * torch.mean(torch.diag(H0)) * torch.eye(n, dtype=H0.dtype)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
            break
        except torch._C._LinAlgError:
            print(f"  cholesky failed at damp {d}, retrying", flush=True)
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


def load_seqs(path, n_seqs, length, skip_code_frac=16, seed=1):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    random.seed(seed)
    docs = [json.loads(l) for l in open(path)]
    random.shuffle(docs)
    seqs, by = [], {}
    for d in docs:
        if d["src"] == "code" and by.get("code", 0) >= max(1, n_seqs // skip_code_frac):
            continue
        ids = tok.encode(d["text"]).ids
        if len(ids) >= length:
            seqs.append(ids[:length])
            by[d["src"]] = by.get(d["src"], 0) + 1
        if len(seqs) == n_seqs:
            break
    return seqs, by


def layer_fwd(m, layer, x, ctx):
    """One decoder layer on a full sequence from empty caches (x [N, h])."""
    cos, sin, mask, z = ctx
    h = rms(x, layer.ln1, layer.eps)
    if layer.kind == "full_attention":
        o = layer.mixer(h, cos, sin, z["k"], z["v"], mask)[0]
    else:
        o = layer.mixer(h, z["conv"], z["rec"], None, None)[0]
    x = x + o
    return x + layer.mlp(rms(x, layer.ln2, layer.eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=128)
    ap.add_argument("--eval", type=int, default=12)
    ap.add_argument("--len", type=int, default=256)
    ap.add_argument("--rtn", action="store_true", help="baseline: round-to-nearest instead of GPTQ")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    c = text_config()
    kept = load_kept()
    m = build_step(load_text_state_dict(), c, kept, args.len, True, False)
    cal, by = load_seqs(CACHE / "corpus" / "train.jsonl", args.seqs, args.len)
    ev, _ = load_seqs(CACHE / "corpus" / "heldout.jsonl", args.eval, args.len, seed=2)
    print("calibration sources", by, "eval seqs", len(ev), flush=True)
    N = args.len
    pos = torch.arange(N)
    cos, sin = m.cos_tab[pos], m.sin_tab[pos]
    mask = torch.cat([torch.full((N, CTX), -1e4), torch.triu(torch.full((N, N), -1e4), 1)], 1)
    sh = cache_shapes(c)
    z = {"k": torch.zeros(sh["k_cache"][1:]), "v": torch.zeros(sh["v_cache"][1:]),
         "conv": torch.zeros(sh["conv_state"][1:]), "rec": torch.zeros(sh["rec_state"][1:])}
    ctx = (cos, sin, mask, z)
    W = m.lm_head.weight
    Xc = [W[torch.tensor(s)] for s in cal]
    Xe = [W[torch.tensor(s)] for s in ev]
    Xr = [x.clone() for x in Xe]                        # fp32 reference stream for eval seqs
    ranges = {}
    t0 = time.time()
    for li, layer in enumerate(m.layers):
        lins = {n: mod for n, mod in layer.named_modules()
                if isinstance(mod, torch.nn.Linear)}
        Xr = [layer_fwd(m, layer, x, ctx) for x in Xr]
        if not args.rtn:
            H = {n: torch.zeros(mod.in_features, mod.in_features, dtype=torch.float64)
                 for n, mod in lins.items()}
            hooks = []
            for n, mod in lins.items():
                def hook(mod, inp, n=n):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                    H[n] += x.T @ x
                hooks.append(mod.register_forward_pre_hook(hook))
            for x in Xc:
                layer_fwd(m, layer, x, ctx)
            for h in hooks:
                h.remove()
        for n, mod in lins.items():
            w = mod.weight.data.float()
            if args.rtn:
                r = torch.stack([best_range(w[:, i:i + BLOCK])[:, 0]
                                 for i in range(0, w.shape[1], BLOCK)], 1)
                Q = quant_rtn(w.reshape(w.shape[0], -1, BLOCK), r[..., None]).reshape(w.shape)
            else:
                try:
                    Q, r = gptq(w, H[n])
                except FloatingPointError:
                    print(f"  {n}: non-finite H; diag min {torch.diag(H[n]).min().item()}", flush=True)
                    raise
            ratio = (Q.abs().max() / w.abs().max()).item() if torch.isfinite(Q).all() else float("inf")
            print(f"  {n}: max|Q|/max|W| = {ratio:.2f}", flush=True)
            if not ratio < 4:
                print(f"  {n}: GPTQ produced non-finite weights -> RTN fallback", flush=True)
                r = torch.stack([best_range(w[:, i:i + BLOCK])[:, 0]
                                 for i in range(0, w.shape[1], BLOCK)], 1)
                Q = quant_rtn(w.reshape(w.shape[0], -1, BLOCK), r[..., None]).reshape(w.shape)
            mod.weight.data.copy_(Q)
            ranges[f"layers.{li}.{n}"] = r
        if not args.rtn:
            Xc = [layer_fwd(m, layer, x, ctx) for x in Xc]
        Xe = [layer_fwd(m, layer, x, ctx) for x in Xe]
        bad = sum(not torch.isfinite(x).all() for x in Xc)
        if bad:   # a quantized layer can blow up one stream; drop it from later Hessians
            Xc = [x for x in Xc if torch.isfinite(x).all()]
            print(f"  dropped {bad} non-finite calibration streams", flush=True)
        print(f"layer {li} done ({time.time() - t0:.0f}s)", flush=True)
    agree = tot = 0
    kl = 0.0
    for a, b in zip(Xe, Xr):
        la = m.lm_head(rms(a, m.norm, 1e-6)).log_softmax(-1)
        lb = m.lm_head(rms(b, m.norm, 1e-6)).log_softmax(-1)
        agree += (la.argmax(-1) == lb.argmax(-1)).sum().item()
        tot += la.shape[0]
        kl += torch.nn.functional.kl_div(la, lb, log_target=True, reduction="sum").item()
    res = {"method": "rtn" if args.rtn else "gptq", "bits": 4, "block": BLOCK, "calib_seqs": len(cal),
           "len": N, "eval_positions": tot, "argmax_agree_vs_fp32": agree / tot, "kl": kl / tot,
           "note": "fp32 trimmed model, int4 transformer Linears (in_proj_a fp), fp head"}
    print(json.dumps(res), flush=True)
    (CACHE / "results").mkdir(exist_ok=True)
    (CACHE / "results" / f"gptq_{res['method']}.json").write_text(json.dumps(res, indent=1))
    if not args.rtn:
        torch.save({"weights": {k + ".weight": m.get_submodule(k).weight.data.clone() for k in ranges},
                    "ranges": ranges}, CACHE / "gptq_int4.pt")


if __name__ == "__main__":
    main()
