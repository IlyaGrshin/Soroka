"""Minimal, export-friendly pure-PyTorch FastConformer + transducer (TDT / RNN-T).

One implementation serves both checkpoints:
  * HF-transformers layout (`ParakeetForTDT`, e.g. moondream/parakeet-ultra, nvidia/parakeet-tdt-0.6b-v3)
  * NeMo layout (`.nemo` model_weights.ckpt, e.g. nvidia/parakeet-unified-en-0.6b)
Weights are remapped to the module names below by `load_hf_state` / `load_nemo_state`.

Math follows NeMo `ConformerEncoder` (rel_pos attention, Transformer-XL biases, dw_striding x8
subsampling, macaron FF with 0.5 residual, conv module with GLU + depthwise + BatchNorm + SiLU),
`RNNTDecoder` (LSTM prediction net, blank_as_pad) and `RNNTJoint` (enc/pred linear, ReLU, out).
Batch is always 1; with a single utterance there is no padding, so no pad mask is needed.
BatchNorm is folded into the depthwise conv at load time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn
import torch.nn.functional as F

NEG = -10000.0  # NeMo uses -10000 for masked scores (INF_VAL)
# How a static bucket's `length` (valid mel frames of zero-padded features) becomes pad masks:
#   "floor": n -> floor((n-1)/2)+1 per stride-2 stage, key bias [1,1,1,T] (original)
#   "cmp":   frame i is valid after k stride-2 stages iff i*2^k < length (comparisons only, same result)
#   "full":  "cmp" with the key bias materialized as [1,1,T,T]
#   "none":  no masking (compile probes only)
LENGTH_MASK = "floor"
LENGTH_PARTS = {"sub", "key", "conv"}  # probes: which pad masks to apply
SUB_LAYOUT = "tf"  # subsampling layout for static buckets with `length`: "tf" [1,C,T,F] (original) | "ft" [1,C,F,T]


@dataclass
class ModelConfig:
    n_mels: int = 128
    d_model: int = 1024
    n_heads: int = 8
    n_layers: int = 24
    ff_dim: int = 4096
    conv_kernel: int = 9
    sub_channels: int = 256
    sub_factor: int = 8
    xscale: bool = False          # multiply subsampling output by sqrt(d_model)
    bias: bool = False            # linear/conv biases inside the conformer layers
    vocab_size: int = 8192        # tokens without blank; blank_id == vocab_size
    pred_hidden: int = 640
    pred_layers: int = 2
    joint_hidden: int = 640
    durations: list[int] = field(default_factory=list)  # empty -> plain RNN-T
    max_frames: int = 1024        # encoder frames covered by the positional table (~82 s)

    @property
    def blank_id(self) -> int:
        return self.vocab_size

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def rel_pos_table(d_model: int, max_len: int) -> torch.Tensor:
    """NeMo RelPositionalEncoding.pe: positions (max_len-1) .. -(max_len-1), interleaved sin/cos.
    Returns [2*max_len-1, d_model] (fp32 computed in fp64 for accuracy)."""
    pos = torch.arange(max_len - 1, -max_len, -1, dtype=torch.float64)[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float64) * -(math.log(10000.0) / d_model))
    pe = torch.zeros(pos.shape[0], d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.float()


class Subsampling(nn.Module):
    """dw_striding x8: conv(1->C,3x3,s2) ReLU [dwconv(3x3,s2) pwconv ReLU] x2, flatten, linear."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c = cfg.sub_channels
        n = int(math.log2(cfg.sub_factor))
        self.layers = nn.ModuleList([nn.Conv2d(1, c, 3, 2, 1), nn.ReLU()])
        for _ in range(n - 1):
            self.layers.extend([nn.Conv2d(c, c, 3, 2, 1, groups=c), nn.Conv2d(c, c, 1), nn.ReLU()])
        self.linear = nn.Linear(c * (cfg.n_mels // cfg.sub_factor), cfg.d_model)

    def forward(self, feats: torch.Tensor, length: torch.Tensor | None = None) -> torch.Tensor:
        """[1, n_mels, T] -> [1, T', D]. With `length` (valid frames of zero-padded feats) the time
        frames past each stage's valid length are zeroed before the next strided conv, so a padded
        static input gives exactly the unpadded result (the conv then sees zeros like its own padding)."""
        ft = SUB_LAYOUT == "ft" and length is not None
        # "ft": [1, C, F, T] with time last (kernels transposed; same math). The pad mask then broadcasts over the last
        # axis; in the [1, C, T, F] layout the time mask was applied to the wrong frames on the Neural Engine.
        x = feats.unsqueeze(1) if ft else feats.transpose(1, 2).unsqueeze(1)  # [1, 1, F, T] / [1, 1, T, F]
        mode = "none" if length is None else LENGTH_MASK
        n = None if mode == "none" else length.to(x.dtype)
        stride = 1
        for layer in self.layers:
            if ft and isinstance(layer, nn.Conv2d):
                x = F.conv2d(x, layer.weight.transpose(2, 3), layer.bias, layer.stride, layer.padding,
                             layer.dilation, layer.groups)
            else:
                x = layer(x)
            if isinstance(layer, nn.Conv2d) and layer.stride[0] == 2 and n is not None:
                stride *= 2
                if mode == "floor":
                    n = torch.floor((n - 1.0) / 2.0) + 1.0
            if isinstance(layer, nn.ReLU) and n is not None and "sub" in LENGTH_PARTS:
                idx = torch.arange(x.shape[3 if ft else 2], dtype=x.dtype, device=x.device)
                ok = ((idx < n) if mode == "floor" else (idx * float(stride) < n)).to(x.dtype)
                x = x * (ok[None, None, None, :] if ft else ok[None, None, :, None])
        if ft:
            x = x.permute(0, 3, 1, 2)  # [1, T, C, F]
            b, t, c, f = x.shape
            x = x.reshape(b, t, c * f)
        else:
            b, c, t, f = x.shape
            x = x.transpose(1, 2).reshape(b, t, c * f)
        return self.linear(x)


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.linear1 = nn.Linear(cfg.d_model, cfg.ff_dim, bias=cfg.bias)
        self.linear2 = nn.Linear(cfg.ff_dim, cfg.d_model, bias=cfg.bias)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class ConvModule(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=cfg.bias)
        # BatchNorm folded in -> always has a bias
        self.depthwise_conv = nn.Conv1d(d, d, cfg.conv_kernel, padding=(cfg.conv_kernel - 1) // 2, groups=d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=cfg.bias)

    def forward(self, x, valid=None):  # [1, T, D]; valid [T] 1/0 (pad mask) or None
        x = x.transpose(1, 2)
        x = F.glu(self.pointwise_conv1(x), dim=1)
        if valid is not None:  # NeMo: zero padded frames before the depthwise conv
            x = x * valid
        x = F.silu(self.depthwise_conv(x))
        return self.pointwise_conv2(x).transpose(1, 2)


class RelPosAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.h, self.dk = h, cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.dk)
        self.q_proj = nn.Linear(d, d, bias=cfg.bias)
        self.k_proj = nn.Linear(d, d, bias=cfg.bias)
        self.v_proj = nn.Linear(d, d, bias=cfg.bias)
        self.o_proj = nn.Linear(d, d, bias=cfg.bias)
        self.relative_k_proj = nn.Linear(d, d, bias=False)
        self.bias_u = nn.Parameter(torch.zeros(h, self.dk))
        self.bias_v = nn.Parameter(torch.zeros(h, self.dk))

    def forward(self, x, pos, mask_bias: torch.Tensor | None):
        # x [1, T, D]; pos [1, 2T-1, D]; mask_bias [1, 1, T, T] additive or None
        t = x.shape[1]
        q = self.q_proj(x).view(1, t, self.h, self.dk)
        k = self.k_proj(x).view(1, t, self.h, self.dk).transpose(1, 2)  # [1,h,T,dk]
        v = self.v_proj(x).view(1, t, self.h, self.dk).transpose(1, 2)
        p = self.relative_k_proj(pos).view(1, 2 * t - 1, self.h, self.dk).transpose(1, 2)  # [1,h,2T-1,dk]
        q_u = ((q + self.bias_u) * self.scale).transpose(1, 2)
        q_v = ((q + self.bias_v) * self.scale).transpose(1, 2)
        ac = q_u @ k.transpose(-2, -1)  # [1,h,T,T]
        bd = q_v @ p.transpose(-2, -1)  # [1,h,T,2T-1]
        scores = ac + rel_shift(bd, t)
        if mask_bias is not None:
            scores = scores + mask_bias
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(1, t, self.h * self.dk)
        return self.o_proj(out)


# Largest flattened row block of the relative shift (elements per head). The Neural Engine compiler rejects the whole
# encoder (`ANECCompileOffline` CompilationFailure → GPU fallback) once the flattened [T*(2T-1)] axis gets large:
# 63 / 77 encoder frames (5 s bucket, streaming window) compile, 188 (15 s) does not. Static T only.
REL_SHIFT_MAX = 16384


def _shift_flat(bd: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """bd [1, h, rows, cols] -> out[a, j] = bd[a, j + rows - 1 - a], j < cols - rows + 1.
    Flat index of (a, j + rows-1-a) in a row-major [rows, cols] block is (rows-1) + a*(cols-1) + j."""
    h = bd.shape[1]
    flat = bd.reshape(1, h, rows * cols)[:, :, rows - 1: rows - 1 + rows * (cols - 1)]
    return flat.reshape(1, h, rows, cols - 1)[..., : cols - rows + 1]


def rel_shift(bd: torch.Tensor, t: int | torch.SymInt) -> torch.Tensor:
    """Transformer-XL relative shift: bd [1, h, T, 2T-1] -> out [1, h, T, T], out[i, j] = bd[i, j + T - 1 - i].
    For a static T whose flattened block exceeds REL_SHIFT_MAX, the shift is done per block of r rows: rows i0..i0+r
    only need columns [T-i0-r, 2T-1-i0) (width T+r-1), which is the same shift on an [r, T+r-1] block."""
    if not isinstance(t, int) or t * (2 * t - 1) <= REL_SHIFT_MAX:
        return _shift_flat(bd, t, 2 * t - 1)
    r = 1
    while (r + 1) * (t + r) <= REL_SHIFT_MAX:
        r += 1
    parts = []
    for i0 in range(0, t, r):
        n = min(r, t - i0)
        parts.append(_shift_flat(bd[:, :, i0: i0 + n, t - i0 - n: 2 * t - 1 - i0], n, t + n - 1))
    return torch.cat(parts, dim=2)


class ConformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.norm_feed_forward1 = nn.LayerNorm(d)
        self.feed_forward1 = FeedForward(cfg)
        self.norm_self_att = nn.LayerNorm(d)
        self.self_attn = RelPosAttention(cfg)
        self.norm_conv = nn.LayerNorm(d)
        self.conv = ConvModule(cfg)
        self.norm_feed_forward2 = nn.LayerNorm(d)
        self.feed_forward2 = FeedForward(cfg)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, pos, mask_bias, valid=None):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos, mask_bias)
        x = x + self.conv(self.norm_conv(x), valid)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


def chunked_rc_mask(t: int | torch.SymInt, context: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """NeMo `chunked_limited_with_rc` mask as an additive bias [1, 1, T, T].

    context = (left, chunk, right) in encoder frames (any numeric dtype). Frame i belongs to chunk
    c = i // chunk and sees frames j with max(c*chunk - left, 0) <= j <= c*chunk + chunk - 1 + right.
    Computed in float (exact for T < 2048), so it exports without integer-division ops.
    """
    ctx = context.to(like.dtype)
    left, chunk, right = ctx[0], ctx[1], ctx[2]
    idx = torch.arange(t, dtype=like.dtype, device=like.device)
    start = torch.floor(idx / chunk) * chunk
    lo = start - left
    hi = start + chunk - 1.0 + right
    j = idx[None, :]
    ok = (j >= lo[:, None]) & (j <= hi[:, None])
    return torch.where(ok, 0.0, NEG).to(like.dtype)[None, None]


class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.subsampling = Subsampling(cfg)
        self.layers = nn.ModuleList([ConformerLayer(cfg) for _ in range(cfg.n_layers)])
        self.register_buffer("pe", rel_pos_table(cfg.d_model, cfg.max_frames), persistent=False)
        self.xscale = math.sqrt(cfg.d_model) if cfg.xscale else 1.0

    def forward(self, feats: torch.Tensor, context: torch.Tensor | None = None,
                length: torch.Tensor | None = None) -> torch.Tensor:
        """feats [1, n_mels, T]; context (left, chunk, right) -> chunked attention mask;
        length [1] = valid mel frames when feats are zero-padded to a static T (NeMo pad mask: padded
        encoder frames are excluded as attention keys and zeroed before every depthwise conv)."""
        x = self.subsampling(feats, length)
        if self.xscale != 1.0:
            x = x * self.xscale
        t = x.shape[1]
        torch._check(t >= 2)  # lets torch.export discharge rel-shift reshape guards (t == 1 cases)
        center = self.cfg.max_frames - 1
        pos = self.pe[center - t + 1: center + t][None]  # positions t-1 .. -(t-1)
        if context is None:
            mask = None
        elif context.dim() == 4:  # precomputed additive mask [1, 1, T, T] (static window: no in-graph index math)
            mask = context.to(x.dtype)
        else:
            mask = chunked_rc_mask(t, context, x)
        valid = None
        if length is not None and LENGTH_MASK != "none":
            n = length.to(x.dtype)
            idx = torch.arange(t, dtype=x.dtype, device=x.device)
            if LENGTH_MASK == "floor":
                for _ in range(int(math.log2(self.cfg.sub_factor))):
                    n = torch.floor((n - 1.0) / 2.0) + 1.0
                valid = (idx < n).to(x.dtype)  # [T']
            else:  # i < ceil(n / 8)  <=>  8 i < n
                valid = (idx * float(self.cfg.sub_factor) < n).to(x.dtype)
            key_bias = ((valid - 1.0) * -NEG)[None, None, None, :]  # 0 valid, NEG padded
            if LENGTH_MASK == "full":
                key_bias = key_bias.expand(1, 1, t, t)
            if "key" in LENGTH_PARTS:
                mask = key_bias if mask is None else torch.minimum(mask, key_bias)
            valid = valid[None, None, :] if "conv" in LENGTH_PARTS else None
        for layer in self.layers:
            x = layer(x, pos, mask, valid)
        return x  # [1, T', D]


class Decoder(nn.Module):
    """LSTM prediction network, one step. Embedding row `blank_id` is zero (blank_as_pad), which is
    also the start-of-sequence input."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size + 1, cfg.pred_hidden)
        self.lstm = nn.LSTM(cfg.pred_hidden, cfg.pred_hidden, cfg.pred_layers, batch_first=True)

    def step(self, token: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        """token int [1,1]; h, c [L, 1, H] -> (out [1, H], h', c'). Explicit LSTM cell math (gates i,f,g,o)."""
        x = self.embedding(token.to(torch.int64))[:, 0]  # [1, H]
        hs, cs = [], []
        for layer in range(self.cfg.pred_layers):
            w_ih = getattr(self.lstm, f"weight_ih_l{layer}")
            w_hh = getattr(self.lstm, f"weight_hh_l{layer}")
            b = getattr(self.lstm, f"bias_ih_l{layer}") + getattr(self.lstm, f"bias_hh_l{layer}")
            gates = F.linear(x, w_ih) + F.linear(h[layer], w_hh) + b
            i, f, g, o = gates.chunk(4, dim=-1)
            c_new = torch.sigmoid(f) * c[layer] + torch.sigmoid(i) * torch.tanh(g)
            h_new = torch.sigmoid(o) * torch.tanh(c_new)
            hs.append(h_new)
            cs.append(c_new)
            x = h_new
        return x, torch.stack(hs), torch.stack(cs)


class LinearConv(nn.Module):
    """nn.Linear as a 1x1 conv (same math). For Neural-Engine assets with LUT weights: a palettized weight feeding a
    conv2d is exact on the ANE, while one behind the transpose that nn.Linear lowers to is miscomputed there
    (corr 0.993 vs CPU for one Conformer layer) and, from ~4 layers on, makes the ANE compiler fail (GPU fallback)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.conv = nn.Conv1d(lin.in_features, lin.out_features, 1, bias=lin.bias is not None)
        self.conv.weight.data = lin.weight.detach()[:, :, None].clone()
        if lin.bias is not None:
            self.conv.bias.data = lin.bias.detach().clone()

    def forward(self, x):  # [..., T, in] -> [..., T, out]
        shape = x.shape
        y = self.conv(x.reshape(1, -1, shape[-1]).transpose(1, 2)).transpose(1, 2)
        return y.reshape(*shape[:-1], y.shape[-1])


def linears_to_convs(module: nn.Module) -> nn.Module:
    """Replaces every nn.Linear inside `module` (in place) by LinearConv; returns `module`."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LinearConv(child))
        else:
            linears_to_convs(child)
    return module


class Transducer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.encoder_projector = nn.Linear(cfg.d_model, cfg.joint_hidden)  # NeMo joint.enc
        self.decoder = Decoder(cfg)
        self.decoder_projector = nn.Linear(cfg.pred_hidden, cfg.joint_hidden)  # NeMo joint.pred
        self.joint_head = nn.Linear(cfg.joint_hidden, cfg.vocab_size + 1 + len(cfg.durations))

    def joint(self, enc: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        return self.joint_head(torch.relu(enc + dec))


# ------------------------------------------------------------------ weight loading ----

def _fold_bn(sd: dict, prefix: str, conv_w: str, conv_b: str | None, bn: str, eps: float = 1e-5):
    w = sd.pop(prefix + conv_w).float()
    b = sd.pop(prefix + conv_b).float() if conv_b and (prefix + conv_b) in sd else torch.zeros(w.shape[0])
    g, beta = sd.pop(prefix + bn + ".weight").float(), sd.pop(prefix + bn + ".bias").float()
    mean, var = sd.pop(prefix + bn + ".running_mean").float(), sd.pop(prefix + bn + ".running_var").float()
    sd.pop(prefix + bn + ".num_batches_tracked", None)
    s = g / torch.sqrt(var + eps)
    sd[prefix + "depthwise_conv.weight"] = w * s[:, None, None]
    sd[prefix + "depthwise_conv.bias"] = (b - mean) * s + beta


def load_hf_state(model: Transducer, sd: dict) -> list[str]:
    """transformers ParakeetForTDT naming -> ours. Returns ignored keys."""
    sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
    out = {}
    for i in range(model.cfg.n_layers):
        _fold_bn(sd, f"encoder.layers.{i}.conv.", "depthwise_conv.weight", "depthwise_conv.bias", "norm")
    for k, v in sd.items():
        nk = k
        if k.startswith("joint.head."):
            nk = k.replace("joint.head.", "joint_head.")
        elif k.startswith("decoder.decoder_projector."):
            nk = k.replace("decoder.decoder_projector.", "decoder_projector.")
        out[nk] = v
    ignored = [k for k in out if k not in model.state_dict()]
    for k in ignored:
        out.pop(k)
    model.load_state_dict(out, strict=True)
    return ignored


NEMO_MAP = [
    ("encoder.pre_encode.conv.", "encoder.subsampling.layers."),
    ("encoder.pre_encode.out.", "encoder.subsampling.linear."),
    (".self_attn.linear_q.", ".self_attn.q_proj."),
    (".self_attn.linear_k.", ".self_attn.k_proj."),
    (".self_attn.linear_v.", ".self_attn.v_proj."),
    (".self_attn.linear_out.", ".self_attn.o_proj."),
    (".self_attn.linear_pos.", ".self_attn.relative_k_proj."),
    (".self_attn.pos_bias_u", ".self_attn.bias_u"),
    (".self_attn.pos_bias_v", ".self_attn.bias_v"),
    ("decoder.prediction.embed.", "decoder.embedding."),
    ("decoder.prediction.dec_rnn.lstm.", "decoder.lstm."),
    ("joint.pred.", "decoder_projector."),
    ("joint.enc.", "encoder_projector."),
    ("joint.joint_net.2.", "joint_head."),
]


def load_nemo_state(model: Transducer, sd: dict) -> list[str]:
    sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
    for i in range(model.cfg.n_layers):
        _fold_bn(sd, f"encoder.layers.{i}.conv.", "depthwise_conv.weight", "depthwise_conv.bias", "batch_norm")
    out = {}
    for k, v in sd.items():
        nk = k
        for a, b in NEMO_MAP:
            nk = nk.replace(a, b)
        out[nk] = v
    ignored = [k for k in out if k not in model.state_dict()]
    for k in ignored:
        out.pop(k)
    model.load_state_dict(out, strict=True)
    return ignored
