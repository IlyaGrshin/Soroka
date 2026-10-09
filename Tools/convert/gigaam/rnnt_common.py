"""Shared code for the GigaAM-v3 e2e_rnnt export (coreml/export.py, export_rnnt_weights.py, coreml_probe/).

Reuses the front-end and loading approach of `common.py`; adds the checkpoint revision, the encoder wrapper
(pad-masked static buckets), the RNN-T decoder/joint wrappers, nn.Linear as a 1x1 conv (ANE), and the files the app
loads next to the model (`write_aux`: frontend.json, window.f32, mel_filters.f32, vocab.json).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import common
from common import N_MELS, SAMPLE_RATE, bucket_frames, encoder_frames  # noqa: F401  (re-exported)

REVISION = "e2e_rnnt"
STEM = "gigaam_v3_e2e_rnnt"
OUT = common.OUT / "e2e_rnnt"                 # the shipped front-end/vocab files (tracked) and the reference outputs
ANE_BUCKETS_S = common.ANE_BUCKETS_S          # 5, 10, 15, 20, 30
BUCKETS = {f"encoder_{s}s": bucket_frames(s) for s in ANE_BUCKETS_S}  # mel frames 499 ... 2999
MIN_FRAMES, MAX_FRAMES = 16, 4000             # dynamic `encoder` bounds (same as e2e_ctc)
MAX_SYMBOLS = 10                              # RNNTGreedyDecoding.max_symbols_per_step
NEG = -10000.0                                # masked attention score (GigaAM forward_attention)
ATT_MAX_SCORES = 16 * 375 * 375               # attention scores per query block (15 s bucket: one block)


def load_asr(revision: str = REVISION):
    """GigaAMASR for `revision`, built like common.load_asr (direct modeling_gigaam import)."""
    from huggingface_hub import snapshot_download
    from hydra.utils import instantiate

    snap = snapshot_download(common.REPO_ID, revision=revision)
    if snap not in sys.path:
        sys.path.insert(0, snap)
    import modeling_gigaam  # noqa: F401

    cfg = json.loads(Path(snap, "config.json").read_text())["cfg"]["model"]
    cfg["cfg"]["decoding"]["model_path"] = str(Path(snap, "tokenizer.model"))
    asr = instantiate(cfg, _recursive_=False)
    state = torch.load(Path(snap, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    asr.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    asr.eval()
    asr.encoder.pos_enc.extend_pe(asr.encoder.pos_emb_max_len, torch.device("cpu"))
    return asr, Path(snap)


# ------------------------------------------------------------------ encoder ----

class Encoder(nn.Module):
    """features [1, 64, T] (+ optional valid mel-frame count `length`) -> encoded [1, 320, T'].

    Batch-1 re-implementation of `ConformerEncoder.forward` that reuses the original submodules,
    followed by the joint's encoder linear (`head.joint.enc`), so the output is what the joint adds.

    With `length` (static buckets: features zero-padded to a fixed T) the padding is masked exactly
    like an unpadded batch-1 call:
      * frames >= valid length are zeroed before each strided subsampling conv (the conv then sees
        zeros, i.e. the same as its own zero padding at the end of an unpadded input),
      * padded encoder frames are excluded as attention keys (score -10000, as GigaAM does),
      * padded frames are zeroed before every depthwise conv (GigaAM's pad_mask).
    So the first T'(length) output frames equal the dynamic `encoder` on the unpadded features.
    """

    def __init__(self, asr):
        super().__init__()
        self.subsampling = asr.encoder.pre_encode.conv  # Sequential(conv, relu, conv, relu)
        self.layers = asr.encoder.layers
        self.proj = asr.head.joint.enc
        pe = asr.encoder.pos_enc.pe  # [2*L, 1, 1, d_k]: cos rows then sin rows
        half = pe.shape[0] // 2
        self.register_buffer("cos", pe[:half].clone(), persistent=False)
        self.register_buffer("sin", pe[half:].clone(), persistent=False)

    @staticmethod
    def _rotate_half(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def _attention(self, attn, x, cos, sin, key_bias):
        # == RotaryPositionMultiHeadAttention.forward (rotary applied to the *inputs* before the
        # q/k projections, exactly as in the original), batch 1, explicit additive key mask.
        t = x.shape[1]
        h, dk = attn.h, attn.d_k
        xr = x[0].view(t, h, dk)  # [T, H, dk]
        c, s = cos[:, 0], sin[:, 0]  # [T, 1, dk]
        qk_in = (xr * c + self._rotate_half(xr) * s).reshape(1, t, h * dk)
        q = attn.linear_q(qk_in).view(1, t, h, dk).transpose(1, 2)
        k = attn.linear_k(qk_in).view(1, t, h, dk).transpose(1, 2)
        v = attn.linear_v(x).view(1, t, h, dk).transpose(1, 2)
        kt = k.transpose(-2, -1)
        # Static long buckets (20/30 s): queries in row blocks of ≤ ATT_MAX_SCORES scores (same math, the softmax is over
        # keys) — smaller Neural Engine tiles; a precaution, the full [1, 16, T, T] graph compiles too
        # (gigaam/RESULTS_palettize.md «ANE re-check»).
        r = t if not isinstance(t, int) or h * t * t <= ATT_MAX_SCORES else max(1, ATT_MAX_SCORES // (h * t))
        outs = []
        for i0 in range(0, t, r) if isinstance(t, int) else [0]:
            qi = q[:, :, i0: i0 + r] if r != t else q
            scores = torch.matmul(qi, kt) * (1.0 / dk ** 0.5)
            if key_bias is not None:
                scores = scores + key_bias
            outs.append(torch.matmul(torch.softmax(scores, dim=-1), v))
        out = (outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)).transpose(1, 2).reshape(1, t, h * dk)
        return attn.linear_out(out)

    def _conv(self, conv, x, valid):
        # == ConformerConvolution.forward with pad_mask (layer_norm variant)
        x = x.transpose(1, 2)
        x = nn.functional.glu(conv.pointwise_conv1(x), dim=1)
        if valid is not None:
            x = x * valid
        x = conv.depthwise_conv(x)
        x = conv.batch_norm(x.transpose(1, 2)).transpose(1, 2)
        x = conv.activation(x)
        return conv.pointwise_conv2(x).transpose(1, 2)

    def forward(self, features: torch.Tensor, length: torch.Tensor | None = None,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        """length: int32 [1] valid mel frames; or valid: float [1, 1, T] 1/0 mel-frame mask
        (prefix of ones). The masks at T/2 and T/4 are strided slices of the mel mask: encoder
        frame j of a stride-2 conv is valid iff j < ceil(n/2) iff input frame 2j is valid."""
        x = features
        if length is not None:  # int32 compare (exact for any T; fp16 is not exact above 2048)
            idx = torch.arange(x.shape[2], dtype=torch.int32)
            valid = (idx < length).to(x.dtype)[None, None, :]
        if valid is not None:
            x = x * valid
        for mod in self.subsampling:
            x = mod(x)
            if isinstance(mod, nn.Conv1d) and valid is not None:
                valid = valid[:, :, ::2]
            if isinstance(mod, nn.ReLU) and valid is not None:
                x = x * valid
        x = x.transpose(1, 2)  # [1, T', 768]
        t = x.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        key_bias = None
        if valid is not None:
            key_bias = ((1.0 - valid) * NEG)[:, :, None, :]  # [1, 1, 1, T']
        for layer in self.layers:
            res = x
            y = layer.feed_forward1(layer.norm_feed_forward1(x))
            res = res + y * layer.fc_factor
            y = self._attention(layer.self_attn, layer.norm_self_att(res), cos, sin, key_bias)
            res = res + y
            y = self._conv(layer.conv, layer.norm_conv(res), valid)
            res = res + y
            y = layer.feed_forward2(layer.norm_feed_forward2(res))
            res = res + y * layer.fc_factor
            x = layer.norm_out(res)
        return self.proj(x).transpose(1, 2)  # [1, 320, T']


class Decoder(nn.Module):
    """One prediction-network step: token int32 [1,1], h/c [1,1,320] -> decoder_out [1,320]
    (already multiplied by the joint's prediction linear `head.joint.pred`), h_out, c_out.

    Explicit LSTM cell (gates i, f, g, o). The embedding row of blank (padding_idx) is zero, so
    token = blank with zero state == GigaAM's start step (`predict(None, None)` uses a zero input).
    """

    def __init__(self, asr):
        super().__init__()
        dec = asr.head.decoder
        self.embed = dec.embed
        self.lstm = dec.lstm
        self.proj = asr.head.joint.pred
        assert self.lstm.num_layers == 1

    def forward(self, token, h, c):
        x = self.embed(token.to(torch.int64))[:, 0]  # [1, 320]
        gates = (nn.functional.linear(x, self.lstm.weight_ih_l0)
                 + nn.functional.linear(h[0], self.lstm.weight_hh_l0)
                 + (self.lstm.bias_ih_l0 + self.lstm.bias_hh_l0))
        i, f, g, o = gates.chunk(4, dim=-1)
        c_new = torch.sigmoid(f) * c[0] + torch.sigmoid(i) * torch.tanh(g)
        h_new = torch.sigmoid(o) * torch.tanh(c_new)
        return self.proj(h_new), h_new[None], c_new[None]


class Joint(nn.Module):
    """encoder_frame [1,320] + decoder_out [1,320] -> token_logits [1,1025] = Linear(relu(sum)).
    Unnormalized (GigaAM applies log_softmax, which does not change the argmax)."""

    def __init__(self, asr):
        super().__init__()
        self.out = asr.head.joint.joint_net[1]

    def forward(self, encoder_frame, decoder_out):
        return self.out(torch.relu(encoder_frame + decoder_out))


class LinearConv(nn.Module):
    """nn.Linear as a 1x1 conv over [..., T, in] (same math; see parakeet/fastconformer.LinearConv). On the Neural
    Engine a LUT weight behind nn.Linear's transpose is miscomputed (Parakeet finding, RESULTS_palettize.md «ANE
    re-check»), so every encoder linear and the joint's encoder projection of the shipped asset is a 1x1 conv."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.conv = nn.Conv1d(lin.in_features, lin.out_features, 1, bias=lin.bias is not None)
        self.conv.weight.data = lin.weight.detach()[:, :, None].clone()
        if lin.bias is not None:
            self.conv.bias.data = lin.bias.detach().clone()

    def forward(self, x):
        shape = x.shape
        y = self.conv(x.reshape(1, -1, shape[-1]).transpose(1, 2)).transpose(1, 2)
        return y.reshape(*shape[:-1], y.shape[-1])


def linears_to_convs(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LinearConv(child))
        else:
            linears_to_convs(child)
    return module


# ------------------------------------------------------------------ decoding ----

def greedy_decode(encoded: np.ndarray, dec_step, joint, blank: int, max_symbols: int = MAX_SYMBOLS,
                  h0: np.ndarray | None = None, trace: list | None = None) -> list[int]:
    """GigaAM RNNTGreedyDecoding._greedy_decode. encoded [T', 320]; dec_step(tok, h, c) ->
    (dec [320], h, c); joint(e [320], d [320]) -> logits [1025].
    trace (optional) collects (t, n_emitted_before, argmax) for every joint call."""
    h = np.zeros((1, 1, 320), np.float32) if h0 is None else h0
    c = np.zeros_like(h)
    dec, h, c = dec_step(blank, h, c)
    ids: list[int] = []
    for t in range(encoded.shape[0]):
        symbols = 0
        while symbols < max_symbols:
            k = int(np.argmax(joint(encoded[t], dec)))
            if trace is not None:
                trace.append((t, len(ids), k))
            if k == blank:
                break
            ids.append(k)
            dec, h, c = dec_step(k, h, c)
            symbols += 1
    return ids


def build_vocab(asr) -> dict:
    sp = asr.decoding.tokenizer.model
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    blank = asr.decoding.blank_id
    assert blank == len(pieces) == asr.head.joint.joint_net[1].out_features - 1
    special = {"unk": sp.unk_id(), "bos": sp.bos_id(), "eos": sp.eos_id(), "pad": sp.pad_id()}
    return {
        "type": "sentencepiece RNN-T",
        "vocab_size": len(pieces) + 1,
        "blank_id": blank,
        "word_boundary": "▁",
        "space_marker": "▁",
        "special_ids": {k: v for k, v in special.items() if v >= 0},
        "byte_fallback_pieces": [i for i, p in enumerate(pieces) if re.fullmatch(r"<0x[0-9A-F]{2}>", p)],
        "detokenize": "concatenate pieces of the emitted ids (blank is never emitted); replace '▁' "
                      "with ' '; trim leading/trailing spaces. Drop special ids (<unk> etc.) if they "
                      "ever appear. Equals sentencepiece decode on the test sets.",
        "pieces": pieces,
    }


def frontend_spec() -> dict:
    """frontend.json: the log-mel front end the Swift side reproduces (LogMelFrontend) and the encoder IO."""
    return {
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "input_scale": "float PCM in [-1, 1] (int16 / 32768)",
        "dither": 0.0,
        "preemphasis": None,
        "n_fft": common.N_FFT,
        "win_length": common.WIN_LENGTH,
        "hop_length": common.HOP_LENGTH,
        "center": False,
        "padding": "none; frame i covers samples [i*160, i*160+320)",
        "num_frames": "1 + (num_samples - 320) // 160 (need >= 320 samples)",
        "window": "Hann periodic (0.5-0.5*cos(2*pi*n/320)) rounded to bfloat16; use window.f32",
        "window_file": "window.f32 (float32 LE, [320])",
        "spectrum": "power = |rfft(frame * window, n=320)|^2 (161 bins, unnormalized DFT)",
        "n_mels": N_MELS,
        "mel_scale": "htk (2595*log10(1+f/700))",
        "mel_norm": None,
        "f_min": 0.0,
        "f_max": SAMPLE_RATE / 2,
        "mel_filters_file": "mel_filters.f32 (float32 LE, row-major [64, 161]); values from "
                            "the checkpoint (bfloat16-rounded torchaudio melscale_fbanks)",
        "mel": "mel[m, t] = sum_k mel_filters[m, k] * power[t, k]",
        "log": f"natural log of clamp(mel, {common.LOG_CLAMP_MIN}, {common.LOG_CLAMP_MAX})",
        "normalization": None,
        "model_input": (f"`encoder`: features float16 [1, 64, T], T in [{MIN_FRAMES}, {MAX_FRAMES}]. "
                        "`encoder_<N>s`: features float16 [1, 64, Tb] = the T valid frames followed by "
                        "zeros (any pad value works, it is masked) + length int32 [1] = T"),
        "ane_buckets": dict(BUCKETS),
        "ane_usage": ("compute features of the real audio only (T frames), pick the smallest bucket "
                      "with Tb >= T, copy them into a zero [1,64,Tb] buffer, pass length=[T], use the "
                      "first T'(T) encoded frames. Pad-masked: equals `encoder` on the unpadded input."),
        "model_output": ("encoded float16 [1, 320, T'] (already multiplied by the joint's encoder "
                         "linear); T' = ((T-1)//2 + 1 - 1)//2 + 1 (40 ms per frame)"),
    }


def write_aux(asr, out: Path) -> None:
    """The files the app loads next to the encoder/step models: frontend.json, window.f32 and mel_filters.f32 (the
    checkpoint's bfloat16-rounded values, verbatim), vocab.json. Same content as the tracked out/e2e_rnnt/ copies."""
    out.mkdir(parents=True, exist_ok=True)
    window, fb = common.frontend_arrays(asr)
    window.astype("<f4").tofile(out / "window.f32")
    fb.astype("<f4").tofile(out / "mel_filters.f32")
    (out / "frontend.json").write_text(json.dumps(frontend_spec(), indent=2, ensure_ascii=False) + "\n")
    (out / "vocab.json").write_text(json.dumps(build_vocab(asr), indent=0, ensure_ascii=False) + "\n")


def detokenize(ids: list[int], vocab: dict) -> str:
    skip = set(vocab["special_ids"].values())
    pieces = vocab["pieces"]
    return "".join(pieces[i] for i in ids if i not in skip).replace("▁", " ").strip()
