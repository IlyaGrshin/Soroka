"""PyTorch Smart Turn v3.2 rebuilt from the fp32 ONNX weights (torch + transformers: the coreml/ venv)."""

import numpy as np
import torch
from torch import nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from common import FRAMES, N_MELS, OUT

# Anonymous ONNX MatMul initializers ([in, out], i.e. transposed Linear weights), in graph order per layer:
# q, k, v, out_proj, fc1, fc2 (mapped with onnx_graph_dump.py: each is followed by the named bias Add).
LAYER_MATMULS = [
    (17, 25, 32, 75, 79, 88),
    (92, 100, 107, 148, 152, 161),
    (165, 173, 180, 221, 225, 234),
    (238, 246, 253, 294, 298, 307),
]
POOL0, POOL2 = 311, 313


class SmartTurn(nn.Module):
    """input_features [1, 80, 800] → prob [1, 1] (sigmoid of the 'turn complete' logit)."""

    def __init__(self):
        super().__init__()
        config = WhisperConfig(num_mel_bins=N_MELS, d_model=384, encoder_layers=4, encoder_attention_heads=6,
                               encoder_ffn_dim=1536, max_source_positions=FRAMES // 2,
                               activation_function="gelu", attn_implementation="eager")
        config._attn_implementation = "eager"
        self.encoder = WhisperEncoder(config)
        self.pool_attention = nn.Sequential(nn.Linear(384, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
                                        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, input_features):
        hidden = self.encoder(input_features=input_features).last_hidden_state  # [1, 400, 384]
        weights = torch.softmax(self.pool_attention(hidden), dim=1)
        pooled = torch.sum(hidden * weights, dim=1, keepdim=True)  # [1, 1, 384]
        # Rank-3 on purpose: the rank-2 Linear→GELU→Linear(64→1) chain failed to load on the Core AI CPU backend
        # (RESULTS.md); the same ops on [1, 1, C] load and run fine, and the shipped Core ML model keeps this graph.
        return torch.sigmoid(self.classifier(pooled))[:, 0, :]


def load_model() -> SmartTurn:
    w = dict(np.load(OUT / "weights_fp32.npz"))
    state = {}
    for name, value in w.items():
        if name.startswith("inner."):
            state[name[len("inner."):]] = torch.from_numpy(value.copy())
    for layer, ids in enumerate(LAYER_MATMULS):
        for proj, i in zip(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
                            "fc1", "fc2"), ids):
            state[f"encoder.layers.{layer}.{proj}.weight"] = torch.from_numpy(w[f"val_{i}"].T.copy())
    state["pool_attention.0.weight"] = torch.from_numpy(w[f"val_{POOL0}"].T.copy())
    state["pool_attention.2.weight"] = torch.from_numpy(w[f"val_{POOL2}"].T.copy())
    model = SmartTurn().eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert not missing, missing
    return model
