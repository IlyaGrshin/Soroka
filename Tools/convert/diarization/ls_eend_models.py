"""LS-EEND (Liang & Li, TASLP 2025; github.com/Audio-WestlakeU/FS-EEND, MIT) streaming step.

One call = one 100 ms output step (one spliced/subsampled feature frame). All recurrent
state is explicit tensor I/O (stateless graph, the caller owns the state):

  inputs                          shape (dims for the DIHARD-III model)
    feat        f32 [1, 345]       spliced log-mel frame (23 mels x 15 context frames)
    enc_kv      f32 [4, 4, 64, 64] encoder retention state per layer/head (dv x dk)
    enc_scale   f32 [4, 4]         encoder retention normalizer (= #frames ingested)
    enc_conv    f32 [4, 256, 15]   encoder causal depthwise-conv caches (GLU outputs)
    cnn_buf     f32 [256, 18]      last 18 encoder embeddings (input of the k=19 smoothing conv)
    dec_kv      f32 [2, 12, 4, 64, 64]  decoder retention state per layer/speaker-slot/head
    dec_scale   f32 [2, 4]         decoder retention normalizer (= #frames decoded)
    ingest      f32 [1]            1 = feat is a real frame; 0 = flush (push a zero embedding)
    decode      f32 [1]            1 = run+commit the attractor decoder; 0 = warm-up (state kept)
  outputs
    logits      f16/f32 [1, 12]    speaker-slot logits (slot 0 is unused/silence; speakers = 1..)
    probs       [1, 11]            sigmoid(logits[:, 1:])
    + new_<state> for every state input (same shape/dtype)

The retention recurrence (decay = 1, no rotary) is:  scale' = scale + 1;
kv' = kv * sqrt(scale / scale') + (k v^T) / sqrt(scale');  out = kv' q.  Zero-initialized
state reproduces the original first step exactly. State math is always float32 (scale reaches
36 000 after an hour; fp16 cannot count past 2048).
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
LS_SRC = ROOT / ".cache" / "FS-EEND" / "LS-EEND"
CKPTS = {"dih3": ("spk_onl_conformer_retention_enc_dec_nonautoreg_dihard3_infer.yaml", "dih3.ckpt"),
         "ch": ("spk_onl_conformer_retention_enc_dec_nonautoreg_callhome_infer.yaml", "ch.ckpt"),
         "ami": ("spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml", "ami.ckpt")}


def load_state_dict(ckpt: str) -> dict:
    """Tensor-only state dict. The upstream Lightning checkpoints (official Google-Drive links
    in the FS-EEND README) pickle a defaultdict, so they need weights_only=False ONCE; the
    tensors are then re-saved and every later load is weights_only=True."""
    safe = ROOT / ".cache" / "ls_eend" / (Path(ckpt).stem + ".tensors.pt")
    if not safe.exists():
        raw = torch.load(ROOT / ".cache" / "ls_eend" / ckpt, map_location="cpu", weights_only=False)  # trusted upstream file
        raw = raw.get("state_dict", raw)
        torch.save({k: v for k, v in raw.items() if isinstance(v, torch.Tensor)}, safe)
    return torch.load(safe, map_location="cpu", weights_only=True)


def load_original(variant: str = "dih3"):
    """Build the original PyTorch model exactly like streaming_infer_dia.py."""
    import hyperpyyaml

    if str(LS_SRC) not in sys.path:
        sys.path.insert(0, str(LS_SRC))
    from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import (  # noqa: E501
        OnlineConformerRetentionDADiarization,
    )

    yaml_name, ckpt = CKPTS[variant]
    with open(LS_SRC / "conf" / yaml_name) as f:
        cfg = hyperpyyaml.load_hyperpyyaml(f)
    in_size = (2 * cfg["data"]["context_recp"] + 1) * cfg["data"]["feat"]["n_mels"]
    model = OnlineConformerRetentionDADiarization(n_speakers=cfg["data"]["num_speakers"],
                                                  in_size=in_size, **cfg["model"]["params"])
    sd = load_state_dict(ckpt)
    sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    sd = {k.replace("dec.attractor_decoder.layers.", "dec.layers."): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, missing
    model.eval()
    return model, cfg


def _retention_step(msr, x, kv, scale, dt):
    """MultiScaleRetention.recurrent_forward with explicit state. x [N,1,D] (compute dtype),
    kv [N,H,dv,dk] f32, scale [H] f32 -> (out [N,1,H*dv] dt, kv', scale')."""
    N = x.shape[0]
    H, dk, dv = msr.num_heads, msr.key_dim, msr.head_dim
    q = msr.q_proj(x).view(N, H, dk)
    k = (msr.k_proj(x) * msr.scaling).view(N, H, dk)
    v = msr.v_proj(x).view(N, H, dv)
    g = msr.g_proj(x)
    new_scale = scale + 1.0
    outer = v.float().unsqueeze(-1) * k.float().unsqueeze(-2)  # [N,H,dv,dk] (broadcast, no K=1 matmul)
    kv = kv * torch.sqrt(scale / new_scale).view(1, H, 1, 1) + outer / torch.sqrt(new_scale).view(1, H, 1, 1)
    out = (q.float().unsqueeze(-2) * kv).sum(-1)  # [N,H,dv]
    out = F.layer_norm(out, (dv,), eps=1e-6).to(dt).reshape(N, 1, H * dv)
    out = msr.gate_fn(g) * out
    return msr.out_proj(out), kv, new_scale


class LSEENDStep(nn.Module):
    def __init__(self, model, max_nspks: int, compute_dtype=torch.float32):
        super().__init__()
        self.enc = model.enc.encoder  # ConformerEncoder
        self.dec = model.dec
        self.cnn = model.cnn
        self.C = max_nspks
        self.dt = compute_dtype
        self.register_buffer("pe", model.dec.pos_enc.pe[0, :max_nspks].detach().clone())  # [C, D]
        self.D = model.n_units

    def forward(self, feat, enc_kv, enc_scale, enc_conv, cnn_buf, dec_kv, dec_scale, ingest, decode):
        dt, D, C = self.dt, self.D, self.C
        # ---------------- encoder (one frame) ----------------
        x = self.enc.layer_norm(self.enc.input_projection(feat.to(dt).unsqueeze(0)))  # [1,1,D]
        new_enc_kv, new_enc_scale, new_enc_conv = [], [], []
        for i, layer in enumerate(self.enc.layers):
            s = layer.sequential
            x = s[0](x)  # half-step FFN residual
            attn = s[1].module
            y, kv_i, sc_i = _retention_step(attn.self_attn, attn.layer_norm(x), enc_kv[i].unsqueeze(0), enc_scale[i], dt)
            x = x + y
            conv = s[2].module.sequential
            h = conv[0](x).transpose(1, 2)  # LN -> [1,D,1]
            h = conv[3](conv[2](h))  # pointwise (2D) + GLU -> [1,D,1]
            padded = torch.cat([enc_conv[i].unsqueeze(0).to(dt), h], dim=2)  # [1,D,16]
            dw = conv[4].conv
            h = F.conv1d(padded, dw.weight, dw.bias, groups=dw.groups)
            h = conv[7](conv[6](conv[5](h)))  # BN, Swish, pointwise
            x = x + h.transpose(1, 2)
            x = s[4](s[3](x))  # FFN residual + final LN
            new_enc_kv.append(kv_i[0])
            new_enc_scale.append(sc_i)
            new_enc_conv.append(padded[0, :, 1:].float())
        emb = x[0, 0].float() * ingest  # [D]; zero during flush
        # ---------------- k=19 smoothing conv over the embedding stream ----------------
        window = torch.cat([cnn_buf, emb.unsqueeze(1)], dim=1)  # [D,19]
        e = F.conv1d(window.to(dt).unsqueeze(0), self.cnn.weight, self.cnn.bias)[0, :, 0].float()  # [D]
        e = e / torch.linalg.vector_norm(e)
        # ---------------- attractor decoder (one frame, C slots) ----------------
        a = self.dec.convert(torch.cat([e.to(dt).unsqueeze(0).expand(C, D), self.pe.to(dt)], -1))  # [C,D]
        x = a.unsqueeze(1)  # [C,1,D]
        new_dec_kv, new_dec_scale = [], []
        for i, layer in enumerate(self.dec.layers):
            x_in = layer.norm11(x) if layer.norm_first else x
            y, kv_i, sc_i = _retention_step(layer.self_attn1, x_in, dec_kv[i], dec_scale[i], dt)
            x = x + y if layer.norm_first else layer.norm11(x + y)
            z = x.reshape(1, C, D)
            if layer.norm_first:
                z = z + layer._sa_block2(layer.norm21(z), None, None)
                z = z + layer._ff_block(layer.norm22(z))
            else:
                z = layer.norm21(z + layer._sa_block2(z, None, None))
                z = layer.norm22(z + layer._ff_block(z))
            x = z.reshape(C, 1, D)
            new_dec_kv.append(kv_i)
            new_dec_scale.append(sc_i)
        att = x[:, 0].float()  # [C,D]
        att = att / torch.linalg.vector_norm(att, dim=-1, keepdim=True)
        logits = (att * e.unsqueeze(0)).sum(-1).unsqueeze(0)  # [1,C]
        d = decode.view(1)
        dec_kv_out = torch.stack(new_dec_kv) * d + dec_kv * (1 - d)
        dec_scale_out = torch.stack(new_dec_scale) * d + dec_scale * (1 - d)
        return (logits.to(dt), torch.sigmoid(logits[:, 1:]).to(dt),
                torch.stack(new_enc_kv), torch.stack(new_enc_scale), torch.stack(new_enc_conv),
                window[:, 1:].contiguous(), dec_kv_out, dec_scale_out)

    def init_state(self):
        L = len(self.enc.layers)
        Ld = len(self.dec.layers)
        msr = self.enc.layers[0].sequential[1].module.self_attn
        H, dk, dv = msr.num_heads, msr.key_dim, msr.head_dim
        dmsr = self.dec.layers[0].self_attn1
        kconv = self.enc.layers[0].sequential[2].module.sequential[4].conv.kernel_size[0]
        return {
            "enc_kv": torch.zeros(L, H, dv, dk), "enc_scale": torch.zeros(L, H),
            "enc_conv": torch.zeros(L, self.D, kconv - 1), "cnn_buf": torch.zeros(self.D, self.cnn.kernel_size[0] - 1),
            "dec_kv": torch.zeros(Ld, self.C, dmsr.num_heads, dmsr.head_dim, dmsr.key_dim),
            "dec_scale": torch.zeros(Ld, dmsr.num_heads),
        }


STATE_NAMES = ["enc_kv", "enc_scale", "enc_conv", "cnn_buf", "dec_kv", "dec_scale"]
INPUT_NAMES = ["feat"] + STATE_NAMES + ["ingest", "decode"]
OUTPUT_NAMES = ["logits", "probs"] + [f"new_{n}" for n in STATE_NAMES]
