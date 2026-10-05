"""Shared pieces for the Whisper large-v3-turbo -> Core AI converter and parity checks.

Model split (one .aimodel, three functions):
  encoder   input_features [1,128,3000] f16      -> encoder_hidden_states [1,1500,1280] f16
  cross_kv  encoder_hidden_states [1,1500,1280]  -> cross_k, cross_v [L,H,1500,Dh] f16
  decoder   input_ids [1,T] i32, position_ids [1,T] i32, cross_k, cross_v
            k_cache, v_cache [L,H,448,Dh] f16 (explicit inputs, caller-owned)
            -> logits [1,T,51866] f16, new_k, new_v [L,H,T,Dh] f16 (caller writes them
               into k_cache/v_cache[:, :, position_ids])
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUT = ROOT / "out"
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

REPOS = {
    "turbo": "openai/whisper-large-v3-turbo",
    "turbo_ru": "dvislobokov/whisper-large-v3-turbo-russian",
}
STEMS = {"turbo": "whisper_large_v3_turbo", "turbo_ru": "whisper_large_v3_turbo_ru"}

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
N_MELS = 128
N_SAMPLES = 30 * SAMPLE_RATE  # fixed 30 s window
N_FRAMES = 3000
MAX_TARGET = 448  # decoder positions / KV cache length


# --------------------------------------------------------------------------- front-end
def hann_periodic(n: int = N_FFT) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float64)


def log_mel(audio: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    """Whisper log-mel, numpy reference of frontend.json. audio float32 mono 16 kHz.

    Returns [128, 3000] float32. Equivalent to HF WhisperFeatureExtractor (numpy path).
    """
    x = np.zeros(N_SAMPLES, dtype=np.float64)
    a = audio[:N_SAMPLES].astype(np.float64)
    x[: len(a)] = a
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")  # center=True, reflect
    n_frames = 1 + (len(x) - N_FFT) // HOP  # 3001
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * hann_periodic()[None]
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1)) ** 2  # [3001, 201]
    power = power[:-1]  # drop last frame -> 3000
    mel = mel_filters.astype(np.float64) @ power.T  # [128, 3000]
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


# --------------------------------------------------------------------------- loading
def load_hf(key: str = "turbo", dtype=torch.float32):
    from transformers import WhisperForConditionalGeneration

    m = WhisperForConditionalGeneration.from_pretrained(
        REPOS[key], dtype=dtype, attn_implementation="eager"
    )
    return m.eval()


def load_processor(key: str = "turbo"):
    from transformers import WhisperProcessor

    return WhisperProcessor.from_pretrained(REPOS[key])


# --------------------------------------------------------------------------- modules
class Encoder(torch.nn.Module):
    """input_features [1,128,3000] -> encoder_hidden_states [1,1500,1280].

    Re-implements WhisperEncoder.forward so the positional add is rank-matched
    ([1,1500,D] + [1,1500,D]); HF adds a rank-2 [1500,D] table, which the ANE compiler
    mis-infers as a [1,1500,1500,D] broadcast.
    """

    def __init__(self, hf):
        super().__init__()
        e = hf.model.encoder
        self.conv1, self.conv2, self.layers, self.ln = e.conv1, e.conv2, e.layers, e.layer_norm
        self.register_buffer("pos", e.embed_positions.weight.detach().clone()[None])

    def forward(self, input_features):
        x = F.gelu(self.conv1(input_features))
        x = F.gelu(self.conv2(x)).permute(0, 2, 1)
        x = x + self.pos
        for layer in self.layers:
            out = layer(x, None, layer_head_mask=None)
            x = out[0] if isinstance(out, tuple) else out
        return self.ln(x)


class CrossKV(torch.nn.Module):
    """encoder_hidden_states [1,S,D] -> cross_k, cross_v [L,H,S,Dh] (per decoder layer)."""

    def __init__(self, hf):
        super().__init__()
        cfg = hf.config
        self.h, self.dh = cfg.decoder_attention_heads, cfg.d_model // cfg.decoder_attention_heads
        self.k = torch.nn.ModuleList([l.encoder_attn.k_proj for l in hf.model.decoder.layers])
        self.v = torch.nn.ModuleList([l.encoder_attn.v_proj for l in hf.model.decoder.layers])

    def forward(self, encoder_hidden_states):
        s = encoder_hidden_states.shape[1]
        ks, vs = [], []
        for k, v in zip(self.k, self.v):
            ks.append(k(encoder_hidden_states).view(s, self.h, self.dh).transpose(0, 1))
            vs.append(v(encoder_hidden_states).view(s, self.h, self.dh).transpose(0, 1))
        return torch.stack(ks), torch.stack(vs)


class Decoder(torch.nn.Module):
    """One decoder call for T new tokens with a static-size self-attention KV cache.

    explicit_cache=False: k_cache/v_cache [L,H,448,Dh] are mutated in place at
    `position_ids` (Core AI state). Broken on the Core AI CPU backend (the state comes back
    with only the latest slot written), so the shipped export uses
    explicit_cache=True: caches are plain inputs (read-only) and the call returns the new
    token's K/V rows [L,H,T,Dh], which the caller copies into slot position_ids itself.
    Query at absolute position p attends to cache slots j <= p, so the caller must have
    filled slots 0..p-1 in earlier calls (or in this one).
    """

    def __init__(self, hf, explicit_cache: bool = False):
        super().__init__()
        self.explicit_cache = explicit_cache
        cfg = hf.config
        dec = hf.model.decoder
        self.h, self.dh = cfg.decoder_attention_heads, cfg.d_model // cfg.decoder_attention_heads
        self.scale = self.dh**-0.5
        self.embed_tokens = dec.embed_tokens
        self.embed_positions = dec.embed_positions.weight  # [448, D]
        self.layers = dec.layers
        self.final_ln = dec.layer_norm
        # Untied copy of the output projection so weight-only quantization can compress it
        # independently of the embedding gather.
        self.lm_head = torch.nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = torch.nn.Parameter(dec.embed_tokens.weight.detach().clone())

    def _heads(self, x):  # [T, D] -> [H, T, Dh]
        return x.view(x.shape[0], self.h, self.dh).transpose(0, 1)

    def forward(self, input_ids, position_ids, cross_k, cross_v, k_cache, v_cache):
        pos = position_ids[0].long()  # [T]
        t = pos.shape[0]
        x = self.embed_tokens(input_ids[0]) + self.embed_positions[pos]  # [T, D]
        # Cache write without data-dependent shapes: index_put/index_copy only allow a
        # dynamic dim 0 in coreai-torch, and a dynamic slice (.item()) lowers to the
        # unsupported sym_max. So select with `where` over all 448 slots. NB: the one-hot
        # matmul form ([448,1] @ [H,1,Dh]) is mis-computed by the Core AI CPU backend, so the
        # exported (T=1) graph broadcasts the new row instead.
        onehot = (torch.arange(MAX_TARGET, device=x.device)[:, None] == pos[None, :]).to(x.dtype)
        written = onehot.sum(-1, keepdim=True) > 0  # [448, 1]
        slots = torch.arange(MAX_TARGET, device=x.device)
        mask = slots[None, :] <= pos[:, None]  # [T, 448]
        bias = torch.where(mask, 0.0, float("-inf")).to(x.dtype)
        new_k, new_v = [], []
        for i, layer in enumerate(self.layers):
            # --- self attention (pre-LN), cache update at `pos`
            r = x
            hx = layer.self_attn_layer_norm(x)
            sa = layer.self_attn
            q = self._heads(sa.q_proj(hx)) * self.scale
            k = self._heads(sa.k_proj(hx))
            v = self._heads(sa.v_proj(hx))
            if t == 1:  # exported path: broadcast the single new row into its slot
                kf = torch.where(written, k, k_cache[i])
                vf = torch.where(written, v, v_cache[i])
            else:  # torch-only multi-token prefill
                kf = torch.where(written, onehot @ k, k_cache[i])
                vf = torch.where(written, onehot @ v, v_cache[i])
            if self.explicit_cache:
                new_k.append(k)
                new_v.append(v)
            else:
                k_cache[i].copy_(kf)
                v_cache[i].copy_(vf)
            att = torch.softmax(q @ kf.transpose(-1, -2) + bias, dim=-1)
            o = (att @ vf).transpose(0, 1).reshape(t, -1)
            x = r + sa.out_proj(o)
            # --- cross attention with precomputed K/V
            r = x
            hx = layer.encoder_attn_layer_norm(x)
            ca = layer.encoder_attn
            q = self._heads(ca.q_proj(hx)) * self.scale
            att = torch.softmax(q @ cross_k[i].transpose(-1, -2), dim=-1)
            o = (att @ cross_v[i]).transpose(0, 1).reshape(t, -1)
            x = r + ca.out_proj(o)
            # --- MLP
            r = x
            hx = layer.final_layer_norm(x)
            x = r + layer.fc2(F.gelu(layer.fc1(hx)))
        x = self.final_ln(x)
        logits = self.lm_head(x)[None]  # [1, T, V]
        if self.explicit_cache:
            return logits, torch.stack(new_k), torch.stack(new_v)  # [L, H, T, Dh]
        return logits


# --------------------------------------------------------------------------- tokens
def special_ids(tok) -> dict:
    g = tok.convert_tokens_to_ids
    return {
        "eot": g("<|endoftext|>"),
        "sot": g("<|startoftranscript|>"),
        "lang": {"ru": g("<|ru|>"), "en": g("<|en|>")},
        "translate": g("<|translate|>"),
        "transcribe": g("<|transcribe|>"),
        "nospeech": g("<|nospeech|>"),
        "notimestamps": g("<|notimestamps|>"),
        "startoflm": g("<|startoflm|>"),
        "startofprev": g("<|startofprev|>"),
        "timestamp_begin": g("<|0.00|>"),
    }


def prompt_ids(ids: dict, lang: str) -> list[int]:
    return [ids["sot"], ids["lang"][lang], ids["transcribe"], ids["notimestamps"]]


def load_json(p: Path):
    return json.loads(Path(p).read_text())
