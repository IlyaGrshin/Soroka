"""Shared bits: Silero VAD v6 16 kHz network re-implemented in plain PyTorch.

The shipped artifact is TorchScript (`silero_vad.jit`) with Python control flow
(sample-rate switch, lazy state init, internal context buffer), which torch.export
can't trace. The 16 kHz network itself is tiny, so it is rebuilt here 1:1 from the
TorchScript code and weights (`_model.*` in the JIT state dict):

  audio [1, 576] = 64 context samples + 512 new samples
  -> reflect-pad right by 64 -> [1, 640]
  -> STFT as conv1d with fixed basis [258, 1, 256], stride 128 -> 4 frames
  -> magnitude sqrt(re^2 + im^2) of 129 bins -> [1, 129, 4]
  -> 4x (Conv1d k=3 p=1 + ReLU), strides 1, 2, 2, 1, channels 128, 64, 64, 128 -> [1, 128, 1]
  -> LSTMCell(128, 128) with state (h, c) = state[0], state[1]
  -> ReLU -> Conv1d 1x1 (128 -> 1) -> Sigmoid -> prob [1, 1]
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CACHE = ROOT / ".cache"

SAMPLE_RATE = 16000
WINDOW = 512
CONTEXT = 64
INPUT_LEN = WINDOW + CONTEXT  # 576
STATE_SHAPE = (2, 1, 128)  # [h; c] x batch x hidden
MODEL_STEM = "silero_vad_v6"


def load_jit():
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=False).eval()


class SileroVAD16k(nn.Module):
    """Pure-tensor Silero VAD v6 16 kHz step: (audio[1,576], state[2,1,128]) -> (prob, state)."""

    def __init__(self, jit) -> None:
        super().__init__()
        sd = {k[len("_model."):]: v.detach().clone().float()
              for k, v in jit.state_dict().items() if k.startswith("_model.")}
        self.register_buffer("basis", sd["stft.forward_basis_buffer"])  # [258, 1, 256]
        self.convs = nn.ModuleList()
        for i, stride in enumerate((1, 2, 2, 1)):
            w = sd[f"encoder.{i}.reparam_conv.weight"]
            conv = nn.Conv1d(w.shape[1], w.shape[0], 3, stride=stride, padding=1)
            conv.weight.data.copy_(w)
            conv.bias.data.copy_(sd[f"encoder.{i}.reparam_conv.bias"])
            self.convs.append(conv)
        self.lstm = nn.LSTMCell(128, 128)
        for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(self.lstm, n).data.copy_(sd[f"decoder.rnn.{n}"])
        self.out = nn.Conv1d(128, 1, 1)
        self.out.weight.data.copy_(sd["decoder.decoder.2.weight"])
        self.out.bias.data.copy_(sd["decoder.decoder.2.bias"])

    def step(self, audio: torch.Tensor, state: torch.Tensor):
        # Reflect pad right by 64 == append audio[..., -65:-1] reversed (explicit flip
        # avoids depending on reflect-pad lowering).
        tail = torch.flip(audio[:, INPUT_LEN - 1 - CONTEXT: INPUT_LEN - 1], dims=[1])
        x = torch.cat([audio, tail], dim=1).unsqueeze(1)  # [1, 1, 640]
        spec = F.conv1d(x, self.basis, stride=128)  # [1, 258, 4]
        re, im = spec[:, :129], spec[:, 129:]
        x = torch.sqrt(re * re + im * im)  # [1, 129, 4]
        for conv in self.convs:
            x = F.relu(conv(x))  # -> [1, 128, 1]
        h, c = self.lstm(x.squeeze(-1), (state[0], state[1]))
        y = torch.sigmoid(self.out(F.relu(h).unsqueeze(-1)))  # [1, 1, 1]
        return y.squeeze(-1), torch.stack([h, c])  # [1, 1], [2, 1, 128]


class ExplicitState(nn.Module):
    """main(audio, state_in) -> (prob, state_out)."""

    def __init__(self, core: SileroVAD16k) -> None:
        super().__init__()
        self.core = core

    def forward(self, audio: torch.Tensor, state_in: torch.Tensor):
        return self.core.step(audio, state_in)


class MutableState(nn.Module):
    """main(audio) -> prob, with `state` [2,1,128] as Core AI mutable state (buffer)."""

    def __init__(self, core: SileroVAD16k) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("state", torch.zeros(STATE_SHAPE))

    def forward(self, audio: torch.Tensor):
        prob, new_state = self.core.step(audio, self.state)
        self.state.copy_(new_state)
        return prob


def jit_probs(jit, audio) -> "torch.Tensor":
    """Reference: original JIT model, streaming 512-sample windows (internal context/state)."""
    jit.reset_states()
    x = torch.as_tensor(audio, dtype=torch.float32)
    n = len(x) // WINDOW
    with torch.inference_mode():
        return torch.tensor([float(jit(x[i * WINDOW:(i + 1) * WINDOW], SAMPLE_RATE))
                             for i in range(n)])
