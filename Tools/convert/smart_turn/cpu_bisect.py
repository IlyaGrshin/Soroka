"""Find which part of the graph makes the CPU (cpu_only) specialization fail to load.

    ../.venv/bin/python cpu_bisect.py            # builds probes, loads each in its own subprocess (one attempt)
"""

import asyncio
import subprocess
import sys

import torch
from torch import nn

from common import FRAMES, N_MELS, OUT

PROBE = OUT / "probe"


class Part(nn.Module):
    def __init__(self, model, stage):
        super().__init__()
        self.m, self.stage = model, stage

    def forward(self, x):
        enc = self.m.encoder
        if self.stage == "conv":
            h = nn.functional.gelu(enc.conv1(x))
            h = nn.functional.gelu(enc.conv2(h))
            return h.permute(0, 2, 1) + enc.embed_positions.weight
        if self.stage == "layer0":
            h = nn.functional.gelu(enc.conv1(x))
            h = nn.functional.gelu(enc.conv2(h))
            h = h.permute(0, 2, 1) + enc.embed_positions.weight
            return enc.layers[0](h, None, layer_head_mask=None)[0]
        hidden = enc(input_features=x).last_hidden_state
        if self.stage == "encoder":
            return hidden
        weights = torch.softmax(self.m.pool_attention(hidden), dim=1)
        pooled = torch.sum(hidden * weights, dim=1)
        if self.stage == "pool":
            return pooled
        c = self.m.classifier
        if self.stage == "cls_ln":
            return c[1](c[0](pooled))
        if self.stage == "cls_noln":
            return c[6](c[5](c[4](c[2](c[0](pooled)))))
        if self.stage == "full3d":
            return torch.sigmoid(c(pooled[:, None, :]))[:, 0, :]
        return torch.sigmoid(c(pooled))


STAGES = ("cls_ln", "cls_noln", "full3d")


def build():
    from coreai_torch import TorchConverter, get_decomp_table

    from model import load_model

    model = load_model()
    PROBE.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        with torch.no_grad():
            ep = torch.export.export(Part(model, stage).eval(), (torch.zeros(1, N_MELS, FRAMES),))
        ep = ep.run_decompositions(get_decomp_table())
        conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
        conv.add_exported_program(ep, input_names=["input_features"], output_names=["out"])
        conv.to_coreai().save_asset(PROBE / f"{stage}.aimodel")


async def load(stage):
    from coreai.runtime import AIModel, SpecializationOptions

    await AIModel.load(str(PROBE / f"{stage}.aimodel"), specialization_options=SpecializationOptions.cpu_only())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        asyncio.run(load(sys.argv[1]))
        print("OK")
    else:
        build()
        for stage in STAGES:
            p = subprocess.run([sys.executable, __file__, stage], capture_output=True, text=True)
            print(stage, "OK" if "OK" in p.stdout else f"FAIL exit={p.returncode} " + p.stderr.strip().splitlines()[-1][:200])
