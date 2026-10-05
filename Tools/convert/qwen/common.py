"""Qwen3.5-0.8B text decoder: paths, HF reference loader, and the export-friendly re-implementation.

The export module `QwenStep` runs N new tokens (static N per function) against caller-owned
explicit caches and returns the new rows/states; see model.json for the I/O contract.

Design constraints (see RESULTS.md / Bench/README.md):
  * no matmul with inner dim 1 (Core AI CPU backend bug): GDN outer products are broadcast muls;
  * no in-graph indexed writes: the host writes new K/V rows into its cache;
  * padded tokens (prefill buckets) carry position_id = -1 and are neutral for the recurrent
    state (beta = 0, g = 0) and the conv state (selected from the last 3 *valid* inputs).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUT = ROOT / "out"
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

REPO_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
STEM = "qwen3_5_0_8b_ruen"

CTX = 4096                      # KV slots per full-attention layer
PREFILL_BUCKETS = (64, 256, 1024)
VERIFY_N = 8
CHUNK = 64                      # gated-delta chunk length for prefill buckets


def snapshot() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO_ID, revision=REVISION))


def text_config() -> dict:
    return json.loads((snapshot() / "config.json").read_text())["text_config"]


def load_text_state_dict(dtype=torch.float32) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    snap = snapshot()
    sd = {}
    for f in sorted(snap.glob("*.safetensors")):
        for k, v in load_file(str(f)).items():
            if k.startswith("model.language_model."):
                sd[k.removeprefix("model.language_model.")] = v.to(dtype)
    return sd


def load_hf_reference(dtype=torch.float32):
    """HF transformers Qwen3_5ForCausalLM (text only, full vocab) with the checkpoint weights."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cfg = AutoConfig.from_pretrained(snapshot()).text_config
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    sd = {"model." + k: v for k, v in load_text_state_dict(dtype).items()}
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True, assign=True)
    model.tie_weights()
    model.eval()
    # rotary buffers are non-persistent -> rebuild on CPU
    model.model.rotary_emb.__init__(cfg)
    return model.to(dtype)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot())


# --------------------------------------------------------------------------- export model

def rms(x, w, eps, plus_one=True):
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (y * ((1.0 + w.float()) if plus_one else w.float())).to(x.dtype)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        h = c["hidden_size"]
        self.H, self.KV, self.D, self.eps = H, KV, D, c["rms_norm_eps"]
        self.q_proj = nn.Linear(h, H * D * 2, bias=False)
        self.k_proj = nn.Linear(h, KV * D, bias=False)
        self.v_proj = nn.Linear(h, KV * D, bias=False)
        self.o_proj = nn.Linear(H * D, h, bias=False)
        self.q_norm = nn.Parameter(torch.zeros(D))
        self.k_norm = nn.Parameter(torch.zeros(D))

    def forward(self, x, cos, sin, k_cache, v_cache, mask):
        # x [N, h]; cos/sin [N, R]; k_cache/v_cache [KV, C, D]; mask [N, C+N] additive
        N = x.shape[0]
        H, KV, D = self.H, self.KV, self.D
        qg = self.q_proj(x).view(N, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        gate = gate.reshape(N, H * D)
        q = rms(q, self.q_norm, self.eps)
        k = rms(self.k_proj(x).view(N, KV, D), self.k_norm, self.eps)
        v = self.v_proj(x).view(N, KV, D)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        q = q.permute(1, 0, 2).reshape(KV, H // KV, N, D)                  # [KV, G, N, D]
        k_new = k.permute(1, 0, 2)                                          # [KV, N, D]
        v_new = v.permute(1, 0, 2)
        keys = torch.cat([k_cache, k_new], dim=1)                           # [KV, C+N, D]
        vals = torch.cat([v_cache, v_new], dim=1)
        s = torch.matmul(q, keys.unsqueeze(1).transpose(-1, -2)) * (D ** -0.5)  # [KV,G,N,C+N]
        p = torch.softmax(s + mask, dim=-1)
        o = torch.matmul(p, vals.unsqueeze(1))                               # [KV,G,N,D]
        o = o.reshape(H, N, D).permute(1, 0, 2).reshape(N, H * D)
        o = o * torch.sigmoid(gate)
        return self.o_proj(o), k_new, v_new


def rope(x, cos, sin):
    # x [N, heads, D]; partial rotary on the first R dims (rotate_half convention)
    R = cos.shape[-1]
    xr, xp = x[..., :R], x[..., R:]
    x1, x2 = xr[..., : R // 2], xr[..., R // 2:]
    c, s = cos[:, None, :], sin[:, None, :]
    rot = torch.cat([-x2, x1], dim=-1)
    return torch.cat([xr * c + rot * s, xp], dim=-1)


class GDN(nn.Module):
    """Gated DeltaNet linear attention (Qwen3.5 `linear_attn`)."""

    def __init__(self, c):
        super().__init__()
        h = c["hidden_size"]
        self.nh = c["linear_num_value_heads"]
        self.dk = c["linear_key_head_dim"]
        self.dv = c["linear_value_head_dim"]
        self.kdim = self.nh * self.dk
        self.vdim = self.nh * self.dv
        self.conv_dim = 2 * self.kdim + self.vdim
        self.K = c["linear_conv_kernel_dim"]
        self.eps = c["rms_norm_eps"]
        self.in_proj_qkv = nn.Linear(h, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(h, self.vdim, bias=False)
        self.in_proj_b = nn.Linear(h, self.nh, bias=False)
        # dt_bias is folded into in_proj_a as an extra input column fed with a constant 1
        # (x_aug = [x, 1]): `a + dt_bias` (a [N>1,16] + param [16]) feeding softplus makes the
        # Core AI CPU backend SIGSEGV at load (tests/probe_gdn.py full-spdt / full-linbias vs full-aug).
        # Plain parameter (not nn.Linear) so it stays fp16: in-dim 1025 has no 32-blocking.
        self.a_w = nn.Parameter(torch.zeros(self.nh, h + 1))
        self.conv_w = nn.Parameter(torch.zeros(self.conv_dim, self.K))      # depthwise taps
        self.A_log = nn.Parameter(torch.zeros(self.nh))
        self.norm_w = nn.Parameter(torch.ones(self.dv))
        self.out_proj = nn.Linear(self.vdim, h, bias=False)

    def forward(self, x, conv_state, rec_state, valid, conv_sel):
        # x [N,h]; conv_state [conv_dim, K-1]; rec_state [nh, dk, dv]; valid [N] (1/0) or None
        N = x.shape[0]
        nh, dk, dv = self.nh, self.dk, self.dv
        qkv = self.in_proj_qkv(x)                                            # [N, conv_dim]
        z = self.in_proj_z(x).view(N, nh, dv)
        b = self.in_proj_b(x)
        a = F.linear(torch.cat([x, torch.ones(N, 1, dtype=x.dtype)], dim=1), self.a_w)  # + dt_bias
        xc = torch.cat([conv_state, qkv.transpose(0, 1)], dim=1)            # [conv_dim, N+K-1]
        # depthwise causal conv as K shifted multiply-adds (no conv / no K=1 matmul)
        acc = xc[:, 0:N] * self.conv_w[:, 0:1]
        for j in range(1, self.K):
            acc = acc + xc[:, j:j + N] * self.conv_w[:, j:j + 1]
        y = F.silu(acc).transpose(0, 1)                                       # [N, conv_dim]
        if conv_sel is None:                                                  # every token valid
            new_conv = xc[:, N:N + self.K - 1]
        else:                                                                 # last K-1 valid inputs
            new_conv = torch.matmul(xc, conv_sel)                             # [conv_dim, K-1]
        q = y[:, :self.kdim].reshape(N, nh, dk)
        k = y[:, self.kdim:2 * self.kdim].reshape(N, nh, dk)
        v = y[:, 2 * self.kdim:].reshape(N, nh, dv)
        q = l2n(q) * (dk ** -0.5)
        k = l2n(k)
        beta = torch.sigmoid(b)                                               # [N, nh]
        g = -torch.exp(self.A_log) * softplus(a)                              # [N, nh]
        if valid is not None:
            beta = beta * valid[:, None]
            g = g * valid[:, None]
        if N % CHUNK == 0 and N >= CHUNK:
            o, S = gdn_chunked(q, k, v, g, beta, rec_state)
        else:
            o, S = gdn_recurrent(q, k, v, g, beta, rec_state)
        o = rms(o, self.norm_w, self.eps, plus_one=False) * F.silu(z)         # gated RMSNorm
        return self.out_proj(o.reshape(N, nh * dv)), new_conv, S


def softplus(x):
    # NB: aten softplus on an [N>1, 16] tensor makes Core AI's CPU backend SIGSEGV while loading
    # the asset (libBNNS, macOS 27.0; tests/probe_gdn.py full-noconv vs full-nosoftplus).
    return torch.relu(x) + torch.log(1.0 + torch.exp(-torch.abs(x)))


def l2n(x):
    # NB: written as a division by sqrt on purpose. The equivalent `x * rsqrt(sum(x*x) + eps)`
    # is computed ~sqrt(D) too large by Core AI (CPU, macOS 27.0): it appears to be fused as an
    # RMS norm (mean instead of sum). Verified with tests/debug_layers.py.
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def gdn_recurrent(q, k, v, g, beta, S):
    """Token-by-token gated delta rule (unrolled; N small). S [nh, dk, dv]."""
    outs = []
    for t in range(q.shape[0]):
        S = S * torch.exp(g[t])[:, None, None]
        kt = k[t][:, :, None]                                                 # [nh, dk, 1]
        mem = (S * kt).sum(1)                                                 # [nh, dv]
        delta = (v[t] - mem) * beta[t][:, None]
        S = S + kt * delta[:, None, :]
        outs.append((S * q[t][:, :, None]).sum(1))
    return torch.stack(outs, 0), S


def unit_lower_inverse(M):
    """(I + M)^-1 for strictly-lower-triangular M [..., L, L] (L power of 2), by block recursion:
    [[A,0],[C,B]]^-1 = [[A^-1,0],[-B^-1 C A^-1, B^-1]]. Stable (unlike the Neumann product, whose
    huge alternating powers cancel catastrophically) and loop-free; every matmul has inner dim >= 2
    (the 2x2 level is done elementwise -- Core AI CPU computes K=1 matmuls incorrectly)."""
    L = M.shape[-1]
    lead = M.shape[:-2]
    one = torch.ones(lead + (1, 1), dtype=M.dtype)
    zero = torch.zeros(lead + (1, 1), dtype=M.dtype)
    blocks = []                                                               # 2x2 diagonal blocks
    for i in range(0, L, 2):
        c = M[..., i + 1:i + 2, i:i + 1]
        blocks.append(torch.cat([torch.cat([one, zero], -1), torch.cat([-c, one], -1)], -2))
    s = 2
    while s < L:
        nxt = []
        for bi in range(0, len(blocks), 2):
            r0 = bi * s
            Ai, Bi = blocks[bi], blocks[bi + 1]
            C = M[..., r0 + s:r0 + 2 * s, r0:r0 + s]
            low = -torch.matmul(torch.matmul(Bi, C), Ai)
            top = torch.cat([Ai, torch.zeros_like(Ai)], -1)
            bot = torch.cat([low, Bi], -1)
            nxt.append(torch.cat([top, bot], -2))
        blocks, s = nxt, 2 * s
    return blocks[0]


def gdn_chunked(q, k, v, g, beta, S):
    """Chunkwise-parallel gated delta rule (HF torch_chunk_gated_delta_rule), chunk = CHUNK.
    The per-chunk triangular solve uses the nilpotent product (I+M)^-1 = prod_s (I+(-M)^(2^s))."""
    N, nh, dk = q.shape
    dv = v.shape[-1]
    L = CHUNK
    nc = N // L
    # [nh, nc, L, d]
    q, k, v = (t.reshape(nc, L, nh, -1).permute(2, 0, 1, 3) for t in (q, k, v))
    g = g.reshape(nc, L, nh).permute(2, 0, 1)                                 # [nh, nc, L]
    beta = beta.reshape(nc, L, nh).permute(2, 0, 1)
    kb = k * beta[..., None]
    vb = v * beta[..., None]
    gc = torch.cumsum(g, dim=-1)                                              # [nh, nc, L]
    tril = torch.tril(torch.ones(L, L, dtype=torch.bool))
    stril = torch.tril(torch.ones(L, L, dtype=torch.bool), diagonal=-1)
    diff = gc[..., :, None] - gc[..., None, :]
    decay = torch.exp(torch.where(tril, diff, torch.full_like(diff, -1e4)))   # lower incl diag
    M = torch.matmul(kb, k.transpose(-1, -2)) * decay
    M = torch.where(stril, M, torch.zeros_like(M))
    T = unit_lower_inverse(M)
    u = torch.matmul(T, vb)                                                 # [nh,nc,L,dv]
    w = torch.matmul(T, kb * torch.exp(gc)[..., None])                        # [nh,nc,L,dk]
    qk = torch.matmul(q, k.transpose(-1, -2)) * decay
    qk = torch.where(tril, qk, torch.zeros_like(qk))
    outs = []
    for i in range(nc):
        gi = gc[:, i]                                                         # [nh, L]
        v_new = u[:, i] - torch.matmul(w[:, i], S)                            # [nh, L, dv]
        o = torch.matmul(q[:, i] * torch.exp(gi)[..., None], S) + torch.matmul(qk[:, i], v_new)
        outs.append(o)
        glast = gi[:, -1:]                                                    # [nh, 1]
        kd = k[:, i] * torch.exp(glast - gi)[..., None]                       # [nh, L, dk]
        S = S * torch.exp(glast)[..., None] + torch.matmul(kd.transpose(-1, -2), v_new)
    o = torch.stack(outs, 1).reshape(nh, N, dv).permute(1, 0, 2)              # [N, nh, dv]
    return o, S


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, i = c["hidden_size"], c["intermediate_size"]
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        h = c["hidden_size"]
        self.kind = kind
        self.mixer = Attn(c) if kind == "full_attention" else GDN(c)
        self.mlp = MLP(c)
        self.ln1 = nn.Parameter(torch.zeros(h))
        self.ln2 = nn.Parameter(torch.zeros(h))
        self.eps = c["rms_norm_eps"]


class QwenStep(nn.Module):
    """One static-N step: N tokens in, caches/states in, new rows/states + logits out.

    inputs : input_ids int32 [1,N], position_ids int32 [1,N] (-1 = padding, valid tokens first),
             k_cache, v_cache f16 [6,2,CTX,256], conv_state f16 [18,6144,3], rec_state f16 [18,16,128,128]
    outputs: logits f16 [1,N,V] (all_logits) or [1,1,V] (last valid token),
             new_k, new_v f16 [6,2,N,256], new_conv_state, new_rec_state
    """

    def __init__(self, c, vocab: int, n: int, all_logits: bool, padded: bool):
        super().__init__()
        self.c = c
        self.n, self.all_logits, self.padded = n, all_logits, padded
        self.embed = nn.Parameter(torch.zeros(vocab, c["hidden_size"]))
        self.layers = nn.ModuleList(Layer(c, t) for t in c["layer_types"])
        self.norm = nn.Parameter(torch.zeros(c["hidden_size"]))
        self.lm_head = nn.Linear(c["hidden_size"], vocab, bias=False)
        rp = c["rope_parameters"]
        R = int(c["head_dim"] * rp["partial_rotary_factor"])
        inv = 1.0 / (rp["rope_theta"] ** (torch.arange(0, R, 2, dtype=torch.float64) / R))
        pos = torch.arange(CTX + 1024, dtype=torch.float64)[:, None] * inv[None]
        emb = torch.cat([pos, pos], dim=-1)
        self.register_buffer("cos_tab", emb.cos().float(), persistent=False)
        self.register_buffer("sin_tab", emb.sin().float(), persistent=False)
        self.tie = True

    def forward(self, input_ids, position_ids, k_cache, v_cache, conv_state, rec_state):
        N = self.n
        ids = input_ids.reshape(N)
        pos = position_ids.reshape(N)
        head_w = self.lm_head.weight
        x = F.embedding(ids, head_w if self.tie else self.embed)             # [N, h]
        p0 = pos[0:1]
        if self.padded:
            valid_b = pos >= 0
            valid = valid_b.to(x.dtype)
            posc = torch.clamp(pos, min=0)
        else:
            valid, posc = None, pos
        cos = F.embedding(posc, self.cos_tab).to(x.dtype)
        sin = F.embedding(posc, self.sin_tab).to(x.dtype)
        # additive attention mask [N, CTX+N]: cached slots < p0, new tokens causal
        slots = torch.arange(CTX, dtype=torch.int32)
        cache_ok = slots[None, :] < p0[:, None]                               # [1, CTX]
        cache_m = torch.where(cache_ok, 0.0, -1e4).to(x.dtype).expand(N, CTX)
        causal = torch.triu(torch.full((N, N), -1e4, dtype=x.dtype), diagonal=1)
        mask = torch.cat([cache_m, causal], dim=1)
        if self.padded:
            n_valid = valid.sum()
            K1 = self.c["linear_conv_kernel_dim"] - 1
            t = torch.arange(N + K1, dtype=x.dtype)[:, None]
            j = torch.arange(K1, dtype=x.dtype)[None, :]
            conv_sel = (t == n_valid + j).to(x.dtype)                         # [N+K1, K1]
        else:
            conv_sel = None
        new_k, new_v, new_conv, new_rec = [], [], [], []
        fa = la = 0
        for layer in self.layers:
            hN = rms(x, layer.ln1, layer.eps)
            if layer.kind == "full_attention":
                o, kn, vn = layer.mixer(hN, cos, sin, k_cache[fa], v_cache[fa], mask)
                new_k.append(kn)
                new_v.append(vn)
                fa += 1
            else:
                o, cs, rs = layer.mixer(hN, conv_state[la], rec_state[la], valid, conv_sel)
                new_conv.append(cs)
                new_rec.append(rs)
                la += 1
            x = x + o
            x = x + layer.mlp(rms(x, layer.ln2, layer.eps))
        if not self.all_logits:
            if self.padded:
                sel = (torch.arange(N, dtype=x.dtype) == (n_valid - 1)).to(x.dtype)
                x = (x * sel[:, None]).sum(0, keepdim=True)
            else:
                x = x[N - 1:N]
        x = rms(x, self.norm, self.c["rms_norm_eps"])
        logits = self.lm_head(x)
        st = lambda xs, ref: torch.stack(xs) if xs else ref[:0]           # truncated debug models
        return (logits[None], st(new_k, k_cache), st(new_v, v_cache),
                st(new_conv, conv_state), st(new_rec, rec_state))


def build_step(sd: dict, c: dict, kept: list[int] | None, n: int, all_logits: bool,
               padded: bool, dtype=torch.float32) -> QwenStep:
    """Build QwenStep from the HF text state dict, slicing embed/lm_head to `kept` ids."""
    emb = sd["embed_tokens.weight"]
    if kept is not None:
        emb = emb[torch.tensor(kept, dtype=torch.long)]
    m = QwenStep(c, emb.shape[0], n, all_logits, padded)
    with torch.no_grad():
        m.embed = None if m.tie else m.embed
        m.lm_head.weight.copy_(emb)
        m.norm.copy_(sd["norm.weight"])
        for i, layer in enumerate(m.layers):
            p = f"layers.{i}."
            layer.ln1.copy_(sd[p + "input_layernorm.weight"])
            layer.ln2.copy_(sd[p + "post_attention_layernorm.weight"])
            for nm in ("gate_proj", "up_proj", "down_proj"):
                getattr(layer.mlp, nm).weight.copy_(sd[p + f"mlp.{nm}.weight"])
            mx = layer.mixer
            if layer.kind == "full_attention":
                a = p + "self_attn."
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(mx, nm).weight.copy_(sd[a + nm + ".weight"])
                mx.q_norm.copy_(sd[a + "q_norm.weight"])
                mx.k_norm.copy_(sd[a + "k_norm.weight"])
            else:
                a = p + "linear_attn."
                for nm in ("in_proj_qkv", "in_proj_z", "in_proj_b", "out_proj"):
                    getattr(mx, nm).weight.copy_(sd[a + nm + ".weight"])
                mx.a_w.copy_(torch.cat([sd[a + "in_proj_a.weight"],
                                                     sd[a + "dt_bias"][:, None]], dim=1))
                mx.conv_w.copy_(sd[a + "conv1d.weight"][:, 0, :])
                mx.A_log.copy_(sd[a + "A_log"])
                mx.norm_w.copy_(sd[a + "norm.weight"])
    return m.to(dtype).eval()


def cache_shapes(c: dict) -> dict:
    n_full = sum(t == "full_attention" for t in c["layer_types"])
    n_lin = len(c["layer_types"]) - n_full
    conv_dim = 2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + \
        c["linear_num_value_heads"] * c["linear_value_head_dim"]
    return {
        "k_cache": (n_full, c["num_key_value_heads"], CTX, c["head_dim"]),
        "v_cache": (n_full, c["num_key_value_heads"], CTX, c["head_dim"]),
        "conv_state": (n_lin, conv_dim, c["linear_conv_kernel_dim"] - 1),
        "rec_state": (n_lin, c["linear_num_value_heads"], c["linear_key_head_dim"],
                      c["linear_value_head_dim"]),
    }


def load_kept() -> list[int]:
    return json.loads((OUT / "vocab_map.json").read_text())["new_to_orig"]


def chat_prompt(tok, system: str | None, user: str) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + \
        [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
