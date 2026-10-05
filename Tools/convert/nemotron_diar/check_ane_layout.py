"""torch-level equivalence of nd_model.StepANE (Neural Engine layout) and nd_model.Step (fp32, CPU)."""

import torch

from common import OUT
from nd_model import Step, StepANE, load_state

sd = load_state(OUT / "nemo_unpacked" / "model_weights.ckpt")
for layers in (3, 31):
    s = Step(sd, 60, layers=layers, rope="cat").eval()
    a = StepANE(s).eval()
    x = torch.randn(1, 60, 512)
    m = torch.ones(1, 60)
    m[0, 47:] = 0
    with torch.no_grad():
        print(layers, "layers: max|Δ|", float((s(x, m) - a(x, m)).abs().max()))
