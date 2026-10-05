"""Re-authored, export-friendly versions of the community-1 neural parts.

SegmentationCore   audio [1, 1, 160000] f32 (10 s @ 16 kHz)  ->  log_probs [1, 589, 7] f16
EmbeddingCore      fbank [1, 998, 80] f32 (raw Kaldi log-mel, no CMN)
                   + masks [1, S, 589] f32 (per-speaker frame weights at segmentation rate)
                   ->  embeddings [1, S, 256] f16          (S = 3, one ResNet pass for all)

Both are authored directly in float16 (weights + activations) with the numerically fragile
reductions (instance norms over 160 000 samples, CMN, weighted statistics pooling) done in
float32 via explicit casts, because a global fp32->fp16 cast pass does not reach inside
`while_loop` bodies and fp16 sums over long axes overflow.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

OUT_DTYPE = [torch.float16]  # compute dtype of the non-f32 parts (set to f32 for torch parity checks)
SEG_SAMPLES = 160000
SEG_FRAMES = 589
N_POWERSET = 7
N_LOCAL_SPK = 3
FBANK_FRAMES = 998
N_MELS = 80
EMB_DIM = 256


def instance_norm_f32(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5):
    """InstanceNorm1d(affine) over the last axis, computed in float32. x: [B, C, T]."""
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).square().mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    return (y * weight.float()[None, :, None] + bias.float()[None, :, None]).to(OUT_DTYPE[0])


class FusedBiLSTM(nn.Module):
    """Multi-layer bidirectional LSTM (batch 1) with both directions advanced together.

    mode="unrolled": static Python loop over time (big graph; fastest on CPU, slow first
                     specialization).  mode="loop": torch while_loop with `unroll` steps per
                     iteration (tiny graph, fast load, best on GPU).
    """

    def __init__(self, lstm: nn.LSTM, mode: str = "unrolled", unroll: int = 19):
        super().__init__()
        assert lstm.bidirectional and lstm.batch_first
        self.L, self.H, self.mode, self.unroll = lstm.num_layers, lstm.hidden_size, mode, unroll
        for l in range(self.L):
            g = lambda n: getattr(lstm, n).detach().clone()
            self.register_buffer(f"wihT{l}", torch.stack([g(f"weight_ih_l{l}"), g(f"weight_ih_l{l}_reverse")]).transpose(1, 2).contiguous())
            self.register_buffer(f"whhT{l}", torch.stack([g(f"weight_hh_l{l}"), g(f"weight_hh_l{l}_reverse")]).transpose(1, 2).contiguous())
            self.register_buffer(f"b{l}", torch.stack([g(f"bias_ih_l{l}") + g(f"bias_hh_l{l}"),
                                                       g(f"bias_ih_l{l}_reverse") + g(f"bias_hh_l{l}_reverse")]))

    @staticmethod
    def _cell(g, h, c, whhT):
        g = g + torch.bmm(h.unsqueeze(1), whhT).squeeze(1)
        i, f, gg, o = g.chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [1, T, I] -> [1, T, 2H]
        x = x[0]
        T, H = x.shape[0], self.H
        for l in range(self.L):
            wihT, whhT, b = getattr(self, f"wihT{l}"), getattr(self, f"whhT{l}"), getattr(self, f"b{l}")
            xg = torch.stack([x @ wihT[0] + b[0], torch.flip(x, [0]) @ wihT[1] + b[1]], 1)  # [T, 2, 4H]
            if self.mode == "unrolled":
                h = torch.zeros(2, H, dtype=x.dtype)
                c = torch.zeros(2, H, dtype=x.dtype)
                hs = []
                for t in range(T):
                    h, c = self._cell(xg[t], h, c, whhT)
                    hs.append(h)
                out = torch.stack(hs)
            else:
                from torch._higher_order_ops.while_loop import while_loop

                U = self.unroll
                assert T % U == 0
                N = T // U
                blocks = xg.reshape(N, U, 2, 4 * H)

                def cond(i, h, c, out):
                    return i < N

                def body(i, h, c, out):
                    blk = torch.index_select(blocks, 0, i.reshape(1))[0]
                    hs = []
                    for u in range(U):
                        h, c = self._cell(blk[u], h, c, whhT)
                        hs.append(h)
                    out = torch.index_copy(out, 0, i.reshape(1), torch.stack(hs).unsqueeze(0))
                    return i + 1, h.clone(), c.clone(), out

                carry = (torch.zeros((), dtype=torch.int64), torch.zeros(2, H, dtype=x.dtype),
                         torch.zeros(2, H, dtype=x.dtype), torch.zeros(N, U, 2, H, dtype=x.dtype))
                out = while_loop(cond, body, carry)[3].reshape(T, 2, H)
            x = torch.cat([out[:, 0], torch.flip(out[:, 1], [0])], -1)
        return x[None]


class SegmentationCore(nn.Module):
    def __init__(self, pyannet, lstm_mode: str = "unrolled"):
        super().__init__()
        sinc = pyannet.sincnet
        self.wav_norm = sinc.wav_norm1d
        with torch.no_grad():
            self.register_buffer("sinc_filters", sinc.conv1d[0].filterbank.filters().detach().clone())
        self.sinc_stride = sinc.conv1d[0].stride
        self.conv1, self.conv2 = sinc.conv1d[1], sinc.conv1d[2]
        self.norms = sinc.norm1d
        self.lstm = FusedBiLSTM(pyannet.lstm, mode=lstm_mode)
        self.linear = pyannet.linear
        self.classifier = pyannet.classifier

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        w = self.wav_norm
        x = instance_norm_f32(audio, w.weight, w.bias, w.eps)  # f32 math -> f16
        x = F.conv1d(x, self.sinc_filters.to(x.dtype), stride=self.sinc_stride)
        x = torch.abs(x)
        x = F.leaky_relu(instance_norm_f32(F.max_pool1d(x, 3), self.norms[0].weight, self.norms[0].bias))
        x = F.leaky_relu(instance_norm_f32(F.max_pool1d(self.conv1(x), 3), self.norms[1].weight, self.norms[1].bias))
        x = F.leaky_relu(instance_norm_f32(F.max_pool1d(self.conv2(x), 3), self.norms[2].weight, self.norms[2].bias))
        x = self.lstm(x.transpose(1, 2))
        for lin in self.linear:
            x = F.leaky_relu(lin(x))
        return torch.log_softmax(self.classifier(x).float(), dim=-1).to(OUT_DTYPE[0])


def nearest_index(n_in: int, n_out: int) -> np.ndarray:
    """torch F.interpolate(mode='nearest') source indices: floor(dst * n_in / n_out)."""
    scale = n_in / n_out
    return np.minimum(np.floor(np.arange(n_out) * scale).astype(np.int64), n_in - 1)


class EmbeddingCore(nn.Module):
    def __init__(self, wespeaker):
        super().__init__()
        r = wespeaker.resnet
        self.conv1, self.bn1 = r.conv1, r.bn1
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.seg_1 = r.seg_1
        self.n_out = wespeaker.num_frames(SEG_SAMPLES)  # 125
        self.register_buffer("mask_idx", torch.from_numpy(nearest_index(SEG_FRAMES, self.n_out)))

    def forward(self, fbank: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        fb = fbank.float()
        fb = fb - fb.mean(dim=1, keepdim=True)  # per-chunk CMN (pyannote compute_fbank)
        x = fb.to(OUT_DTYPE[0]).transpose(1, 2).unsqueeze(1)  # [1, 1, 80, T]
        x = F.relu(self.bn1(self.conv1(x)))
        for layer in self.layers:
            x = layer(x)
        b, c, f, t = x.shape
        x = x.reshape(b, c * f, t).float()  # [1, 2560, 125]
        w = torch.index_select(masks.float(), 2, self.mask_idx)  # [1, S, 125] nearest
        # weighted mean / unbiased std per speaker (pyannote StatsPool._pool), in float32
        v1 = w.sum(-1, keepdim=True) + 1e-8  # [1, S, 1]
        mean = torch.einsum("bst,bct->bsc", w, x) / v1  # [1, S, 2560]
        dx2 = (x.unsqueeze(1) - mean.unsqueeze(-1)).square()  # [1, S, 2560, 125]
        v2 = w.square().sum(-1, keepdim=True)
        var = (dx2 * w.unsqueeze(2)).sum(-1) / (v1 - v2 / v1 + 1e-8).clamp(min=1e-3)
        std = torch.sqrt(var)
        stats = torch.cat([mean, std], -1).to(OUT_DTYPE[0])
        return self.seg_1(stats)


def load_pyannote_models():
    from pyannote.audio import Model

    from common import pyannote_snapshot

    snap = pyannote_snapshot()
    seg = Model.from_pretrained(str(snap / "segmentation" / "pytorch_model.bin")).eval()
    emb = Model.from_pretrained(str(snap / "embedding" / "pytorch_model.bin")).eval()
    return seg, emb, snap
