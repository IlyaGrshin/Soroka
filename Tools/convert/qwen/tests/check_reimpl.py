"""Re-implementation vs HF transformers (fp32, full vocab): chunked prefill + recurrent decode."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from common import *

torch.manual_seed(0)
c = text_config()
sd = load_text_state_dict()
tok = load_tokenizer()
hf = load_hf_reference()
text = chat_prompt(tok, "Ты редактор.", "Привет, это ну типа тест, короче, проверка модели. Hello world, how are you doing today? " * 3)
ids = tok(text)["input_ids"]
print("prompt tokens", len(ids))
with torch.no_grad():
    ref = hf(torch.tensor([ids])).logits[0]
print("hf argmax last", ref[-1].argmax().item())

shp = cache_shapes(c)
st = {k: torch.zeros(v) for k, v in shp.items()}

def run(m, toks, p0, n):
    nv = len(toks)
    ii = torch.zeros(1, n, dtype=torch.int32); ii[0, :nv] = torch.tensor(toks)
    pp = torch.full((1, n), -1, dtype=torch.int32); pp[0, :nv] = torch.arange(p0, p0 + nv)
    with torch.no_grad():
        lg, nk, nvv, cs, rs = m(ii, pp, st["k_cache"], st["v_cache"], st["conv_state"], st["rec_state"])
    st["k_cache"][:, :, p0:p0 + nv] = nk[:, :, :nv]; st["v_cache"][:, :, p0:p0 + nv] = nvv[:, :, :nv]
    st["conv_state"], st["rec_state"] = cs, rs
    return lg[0]

pre = build_step(sd, c, None, 64, False, True)
dec = build_step(sd, c, None, 1, True, False)
ver = build_step(sd, c, None, 8, True, False)
# prefill first 100 tokens as 64 + 36(padded), then decode rest one by one / verify by 8
P = 100
lg = run(pre, ids[:64], 0, 64); print("chunk0 last diff", (lg[-1] - ref[63]).abs().max().item())
lg = run(pre, ids[64:P], 64, 64); print("chunk1 (padded) last diff", (lg[-1] - ref[P - 1]).abs().max().item(), lg[-1].argmax().item(), ref[P-1].argmax().item())
p = P
while p + 8 <= len(ids):
    lg = run(ver, ids[p:p + 8], p, 8)
    d = (lg - ref[p:p + 8]).abs().max().item()
    agree = (lg.argmax(-1) == ref[p:p + 8].argmax(-1)).float().mean().item()
    print(f"verify@{p} maxdiff {d:.4f} agree {agree}")
    p += 8
for q in range(p, len(ids)):
    lg = run(dec, ids[q:q + 1], q, 1)
    print(f"decode@{q} maxdiff {(lg[0] - ref[q]).abs().max().item():.4f}")
