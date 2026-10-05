"""int4 sensitivity study in PyTorch (fake quant: symmetric absmax per-block along input dim, RTN).
Teacher-forced argmax agreement + mean KL vs the fp32 trimmed model on held-out RU/EN text."""
import sys, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from common import *
from tokenizers import Tokenizer

def fq(w, bits, block):
    qmax = 2 ** (bits - 1) - 1
    o, i = w.shape
    wb = w.reshape(o, i // block, block)
    s = wb.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    return (torch.clamp(torch.round(wb / s), -qmax - 1, qmax) * s).reshape(o, i)

c = text_config(); sd = load_text_state_dict(); kept = load_kept()
tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
docs = [json.loads(l) for l in open(CACHE / "corpus" / "heldout.jsonl")]
docs = [d for d in docs if d["src"] in ("wiki_ru", "wiki_en", "oasst_ru", "oasst_en", "opus_ru")]
seqs = []
for d in docs:
    ids = tok.encode(d["text"]).ids
    if len(ids) >= 256: seqs.append(ids[:256])
    if len(seqs) == 6: break
N = 256
base = build_step(sd, c, kept, N, True, True)
z = {k: torch.zeros(v) for k, v in cache_shapes(c).items()}
def logits(m):
    out = []
    for s in seqs:
        with torch.no_grad():
            out.append(m(torch.tensor([s], dtype=torch.int32), torch.arange(N, dtype=torch.int32)[None], *z.values())[0][0])
    return torch.cat(out)
ref = logits(base)
orig = {n: p.detach().clone() for n, p in base.named_parameters()}
def lin_names():
    return [n for n, mod in base.named_modules() if isinstance(mod, torch.nn.Linear)]
def evaluate(name, rule):
    with torch.no_grad():
        for n in lin_names():
            w = orig[n + ".weight"]
            r = rule(n)
            base.get_submodule(n).weight.copy_(w if r is None else fq(w, *r))
    x = logits(base)
    agree = (x.argmax(-1) == ref.argmax(-1)).float().mean().item()
    kl = torch.nn.functional.kl_div(x.log_softmax(-1), ref.log_softmax(-1), log_target=True, reduction="batchmean").item()
    print(f"{name:40s} agree {agree:.4f}  KL {kl:.4f}", flush=True)
H8 = (8, 32)
def mk(default, overrides):
    def rule(n):
        if n == "lm_head": return H8
        for pat, r in overrides:
            if re.search(pat, n): return r
        return default
    return rule
exps = sys.argv[1:] or ["all"]
evaluate("int8 b32 everything", mk((8, 32), []))
evaluate("fp transformer, int8 head", mk(None, []))
evaluate("int4 b32", mk((4, 32), []))
evaluate("int4 b16", mk((4, 16), []))
for grp, pat in [("gdn qkv", r"in_proj_qkv"), ("gdn z", r"in_proj_z"), ("gdn a/b", r"in_proj_[ab]"), ("gdn out", r"out_proj"),
                 ("attn", r"mixer\.(q|k|v|o)_proj"), ("mlp gate/up", r"(gate|up)_proj"), ("mlp down", r"down_proj"),
                 ("layers 0-1", r"layers\.(0|1)\."), ("layers 22-23", r"layers\.(22|23)\.")]:
    evaluate(f"int4 b32, {grp} int8", mk((4, 32), [(pat, (8, 32))]))
