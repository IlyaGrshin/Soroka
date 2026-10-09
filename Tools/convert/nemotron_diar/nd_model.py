"""Export-friendly re-authoring of Nemotron 3 Diarization (NeMo `SortformerEncLabelModel`, RoPE Transformer).

Plain torch, loads the NeMo checkpoint (`model_weights.ckpt` inside the .nemo, bf16 weights). Two pieces:

* `embed(mel)`: feature stacking (8 × 128 mel frames → 1024) and the bias-free projection to 512 = the
  "pre-encode" embeddings that the speaker cache and FIFO store. Done in Swift (one 1024×512 matmul per 80 ms).
* `Step`: one streaming step on a STATIC sequence of N pre-encoded frames laid out as
  [speaker cache | FIFO | chunk | right context | padding], `mask` = 1 on the valid prefix.
  RoPE positions are 0..N-1 (the valid frames form a prefix, so they get exactly NeMo's positions), padded keys are
  masked out of the attention and padded frames are zeroed before the sub-pixel conv (whose kernel spans ±1 frame),
  so the outputs on valid frames equal NeMo's on the unpadded sequence.
  Output: `probs` [1, 8·N, 8] sigmoid speaker probabilities at 10 ms (×mask).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

D, H, HD, LAYERS, FF, TF, N_SPK, SUB, N_MELS = 512, 8, 64, 31, 2048, 192, 8, 8, 128


def load_state(path) -> dict[str, torch.Tensor]:
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    return {k: v.float() for k, v in sd.items()}


def front_end_constants(sd) -> dict:
    """The arrays the Swift NemotronDiarizer loads next to the step model (`<name>.f32`, float32 LE): the checkpoint's
    bf16-rounded Hann window and mel filters, the pre-encode projection and the learnable silence embedding."""
    return {"window": sd["preprocessor.featurizer.window"].numpy(),                 # [400]
            "mel_filters": sd["preprocessor.featurizer.fb"][0].numpy(),             # [128, 257]
            "pre_encode": sd["encoder.pre_encode.proj.weight"].numpy(),             # [512, 1024]
            "silence": sd["sortformer_modules.learnable_sil_emb"].numpy()}          # [512]


def embed(mel: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """mel [T, 128] (T multiple of 8) → [T/8, 512]."""
    t = mel.shape[0]
    return mel.reshape(t // SUB, SUB * N_MELS) @ w.T


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D)
        self.norm2 = nn.LayerNorm(D)
        self.ff1 = nn.Linear(D, FF)
        self.ff2 = nn.Linear(FF, D)


def rotate_half(x):
    return torch.cat((-x[..., HD // 2:], x[..., : HD // 2]), dim=-1)


class Step(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor], n: int, layers: int = LAYERS, gelu: str = "none",
                 rope: str = "cat", use_mask: bool = True):
        super().__init__()
        self.n, self.n_layers, self.gelu, self.rope, self.use_mask = n, layers, gelu, rope, use_mask
        self.embed_norm = nn.LayerNorm(D)
        self.layers = nn.ModuleList(Layer() for _ in range(layers))
        self.final_norm = nn.LayerNorm(D)
        self.proj = nn.Linear(D, TF)
        self.upsample = nn.Conv1d(TF, TF * SUB, kernel_size=3, padding=1)
        self.hidden = nn.Linear(TF, TF)
        self.spk = nn.Linear(TF, N_SPK)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
        freqs = torch.outer(torch.arange(n, dtype=torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None], persistent=False)  # [1,1,N,64]
        self.register_buffer("sin", emb.sin()[None, None], persistent=False)
        rot = torch.zeros(HD, HD)  # rotate_half(x) == x @ rot
        rot[torch.arange(HD // 2) + HD // 2, torch.arange(HD // 2)] = -1.0
        rot[torch.arange(HD // 2), torch.arange(HD // 2) + HD // 2] = 1.0
        self.register_buffer("rot", rot, persistent=False)
        self._load(sd)

    def _load(self, sd):
        p = "encoder."
        m = {"embed_norm.weight": sd[p + "embed_norm.weight"], "embed_norm.bias": sd[p + "embed_norm.bias"],
             "final_norm.weight": sd[p + "final_norm.weight"], "final_norm.bias": sd[p + "final_norm.bias"]}
        for i in range(self.n_layers):
            q = f"{p}layers.{i}."
            m |= {f"layers.{i}.norm1.weight": sd[q + "norm1.weight"], f"layers.{i}.norm1.bias": sd[q + "norm1.bias"],
                  f"layers.{i}.qkv.weight": sd[q + "attn.w_qkv.weight"],
                  f"layers.{i}.out.weight": sd[q + "attn.out_proj.weight"], f"layers.{i}.out.bias": sd[q + "attn.out_proj.bias"],
                  f"layers.{i}.norm2.weight": sd[q + "norm2.weight"], f"layers.{i}.norm2.bias": sd[q + "norm2.bias"],
                  f"layers.{i}.ff1.weight": sd[q + "ffn.net.0.weight"], f"layers.{i}.ff1.bias": sd[q + "ffn.net.0.bias"],
                  f"layers.{i}.ff2.weight": sd[q + "ffn.net.3.weight"], f"layers.{i}.ff2.bias": sd[q + "ffn.net.3.bias"]}
        s = "sortformer_modules."
        m |= {"proj.weight": sd[s + "encoder_proj.weight"], "proj.bias": sd[s + "encoder_proj.bias"],
              "upsample.weight": sd[s + "subpixel_upsample.weight"], "upsample.bias": sd[s + "subpixel_upsample.bias"],
              "hidden.weight": sd[s + "first_hidden_to_hidden.weight"], "hidden.bias": sd[s + "first_hidden_to_hidden.bias"],
              "spk.weight": sd[s + "single_hidden_to_spks.weight"], "spk.bias": sd[s + "single_hidden_to_spks.bias"]}
        missing, unexpected = self.load_state_dict(m, strict=False)
        assert not unexpected and all(k in ("cos", "sin", "rot") for k in missing), (missing, unexpected)

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n = self.n
        bias = ((mask - 1.0) * 10000.0).reshape(1, 1, 1, n)       # additive key mask
        x = self.embed_norm(embeds)                                 # [1, N, 512]
        scale = 1.0 / math.sqrt(HD)
        for layer in self.layers:
            h = layer.norm1(x)
            qkv = layer.qkv(h).reshape(1, n, 3, H, HD).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]                         # [1, H, N, 64]
            if self.rope == "matmul":
                q = q * self.cos + torch.matmul(q, self.rot) * self.sin
                k = k * self.cos + torch.matmul(k, self.rot) * self.sin
            else:
                q = q * self.cos + rotate_half(q) * self.sin
                k = k * self.cos + rotate_half(k) * self.sin
            scores = torch.matmul(q * scale, k.transpose(-1, -2))
            att = torch.softmax(scores + bias if self.use_mask else scores, dim=-1)
            o = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(1, n, D)
            x = x + layer.out(o)
            x = x + layer.ff2(F.gelu(layer.ff1(layer.norm2(x)), approximate=self.gelu))
        x = self.final_norm(x)
        y = self.proj(x) * mask.reshape(1, n, 1)                    # zero padded frames (conv spans ±1 frame)
        y = self.upsample(y.transpose(1, 2)).transpose(1, 2)       # [1, N, 8·192]
        y = y.reshape(1, n * SUB, TF)
        y = self.spk(F.relu(self.hidden(F.relu(y))))
        out_mask = mask.reshape(1, n, 1, 1).expand(1, n, SUB, 1).reshape(1, n * SUB, 1)
        return torch.sigmoid(y) * out_mask


def _ln_cf(x, w, b, eps=1e-5):
    """LayerNorm over channels of a channels-first [1, C, 1, S] tensor."""
    mu = x.mean(dim=1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=1, keepdim=True)
    return xc * torch.rsqrt(var + eps) * w + b


class StepANE(nn.Module):
    """Same math as `Step` in the Neural Engine layout (ml-ane-transformers style): activations [1, C, 1, S], linears as
    1×1 convs, per-head attention with einsum (keys on axis 1), RoPE rotate-half as a grouped 1×1 conv.
    I/O identical to `Step`: embeds [1, N, 512], mask [1, N] → probs [1, 8N, 8]."""

    def __init__(self, step: Step):
        super().__init__()
        n = self.n = step.n
        cf = lambda lin: nn.Parameter(lin.weight.detach().reshape(*lin.weight.shape, 1, 1).clone(), requires_grad=False)
        vec = lambda t: nn.Parameter(t.detach().reshape(1, -1, 1, 1).clone(), requires_grad=False)
        self.ln = nn.ParameterList()
        self.w = nn.ParameterList()
        for layer in step.layers:
            self.ln.extend([vec(layer.norm1.weight), vec(layer.norm1.bias), vec(layer.norm2.weight), vec(layer.norm2.bias)])
            self.w.extend([cf(layer.qkv), cf(layer.out), vec(layer.out.bias), cf(layer.ff1), vec(layer.ff1.bias),
                           cf(layer.ff2), vec(layer.ff2.bias)])
        self.n_layers = len(step.layers)
        self.gelu = step.gelu
        self.embed_ln = nn.ParameterList([vec(step.embed_norm.weight), vec(step.embed_norm.bias)])
        self.final_ln = nn.ParameterList([vec(step.final_norm.weight), vec(step.final_norm.bias)])
        self.proj_w, self.proj_b = cf(step.proj), vec(step.proj.bias)
        self.up_w = nn.Parameter(step.upsample.weight.detach().unsqueeze(2).clone(), requires_grad=False)  # [1536,192,1,3]
        self.up_b = nn.Parameter(step.upsample.bias.detach().clone(), requires_grad=False)
        self.hid_w, self.hid_b = cf(step.hidden), vec(step.hidden.bias)
        self.spk_w, self.spk_b = cf(step.spk), vec(step.spk.bias)
        # cos/sin over channels (per head, tiled) × time: [1, 512, 1, N]
        cos = step.cos[0, 0].T.repeat(H, 1)  # [512, N]
        sin = step.sin[0, 0].T.repeat(H, 1)
        self.register_buffer("cos", cos.reshape(1, D, 1, n).contiguous(), persistent=False)
        self.register_buffer("sin", sin.reshape(1, D, 1, n).contiguous(), persistent=False)
        rot = step.rot.T.contiguous()  # y = rotate_half(x): y_c = sum_j rot.T[c, j] x_j
        self.register_buffer("rot", rot.repeat(H, 1).reshape(D, HD, 1, 1).contiguous(), persistent=False)

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n = self.n
        x = embeds.transpose(1, 2).reshape(1, D, 1, n)
        bias = ((mask - 1.0) * 10000.0).reshape(1, n, 1, 1)        # keys on axis 1
        x = _ln_cf(x, self.embed_ln[0], self.embed_ln[1])
        scale = 1.0 / math.sqrt(HD)
        for i in range(self.n_layers):
            n1w, n1b, n2w, n2b = self.ln[4 * i: 4 * i + 4]
            qkv_w, out_w, out_b, ff1_w, ff1_b, ff2_w, ff2_b = self.w[7 * i: 7 * i + 7]
            h = _ln_cf(x, n1w, n1b)
            qkv = F.conv2d(h, qkv_w)
            q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
            q = q * self.cos + F.conv2d(q, self.rot, groups=H) * self.sin
            k = k * self.cos + F.conv2d(k, self.rot, groups=H) * self.sin
            q = q * scale
            heads = []
            for hh in range(H):
                sl = slice(hh * HD, (hh + 1) * HD)
                qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]                       # [1, 64, 1, N]
                w = torch.einsum("bchq,bkhc->bkhq", qh, kh.permute(0, 3, 2, 1))  # [1, Nk, 1, Nq]
                w = torch.softmax(w + bias, dim=1)
                heads.append(torch.einsum("bkhq,bchk->bchq", w, vh))            # [1, 64, 1, Nq]
            o = torch.cat(heads, dim=1)
            x = x + F.conv2d(o, out_w) + out_b
            h = F.gelu(F.conv2d(_ln_cf(x, n2w, n2b), ff1_w) + ff1_b, approximate=self.gelu)
            x = x + F.conv2d(h, ff2_w) + ff2_b
        x = _ln_cf(x, self.final_ln[0], self.final_ln[1])
        y = (F.conv2d(x, self.proj_w) + self.proj_b) * mask.reshape(1, 1, 1, n)   # [1, 192, 1, N]
        y = F.conv2d(y, self.up_w, self.up_b, padding=(0, 1))                       # [1, 8·192, 1, N]
        y = y.reshape(1, SUB, TF, n).transpose(1, 2)                                # [1, 192, 8, N]
        y = F.conv2d(F.relu(F.conv2d(F.relu(y), self.hid_w) + self.hid_b), self.spk_w) + self.spk_b  # [1, 8spk, 8u, N]
        y = torch.sigmoid(y) * mask.reshape(1, 1, 1, n)
        return y.permute(0, 3, 2, 1).reshape(1, n * SUB, N_SPK)
