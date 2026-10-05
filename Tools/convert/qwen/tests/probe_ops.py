"""Tiny single-op probes to find what crashes Core AI CPU at load. usage: probe_ops.py NAME (export+run once)"""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
import torch.nn.functional as F
from common import CACHE, unit_lower_inverse
from coreai.runtime import AIModelAssetMetadata, AIModel, NDArray, SpecializationOptions
from coreai_opt.casting import cast_fp32_to_fp16
from coreai_torch import TorchConverter, get_decomp_table

class Cumsum(torch.nn.Module):
    def forward(self, g): return torch.cumsum(g, dim=-1)
class Inv(torch.nn.Module):
    def forward(self, g):
        M = torch.tril(g[..., :, None] * g[..., None, :], diagonal=-1) * 0.1
        return unit_lower_inverse(M)
class Sel(torch.nn.Module):
    def forward(self, g):
        pos = (g[0, 0] * 100).to(torch.int32) - 10          # some -1s
        valid = (pos >= 0).to(g.dtype); n = valid.sum()
        t = torch.arange(67, dtype=g.dtype)[:, None]; j = torch.arange(3, dtype=g.dtype)[None, :]
        return (t == n + j).to(g.dtype)
class Decay(torch.nn.Module):
    def forward(self, g):
        L = g.shape[-1]
        tril = torch.tril(torch.ones(L, L, dtype=torch.bool))
        d = g[..., :, None] - g[..., None, :]
        return torch.exp(torch.where(tril, d, torch.full_like(d, -1e4)))
class Sp(torch.nn.Module):
    def forward(self, g): return F.softplus(g[0, :, :16] - 0.5)
class Ex(torch.nn.Module):
    def forward(self, g): return torch.exp(g[0, :, :16] - 0.5)
class Lg(torch.nn.Module):
    def forward(self, g): return torch.log(g[0, :, :16] + 0.5)
class Gate(torch.nn.Module):     # the GDN decay expression with manual softplus
    def __init__(self):
        super().__init__(); self.A = torch.nn.Parameter(torch.randn(16)); self.dt = torch.nn.Parameter(torch.randn(16))
    def forward(self, g):
        x = g[0, :, :16] + self.dt
        return -torch.exp(self.A) * (torch.relu(x) + torch.log(1.0 + torch.exp(-torch.abs(x))))
class LinSp(torch.nn.Module):
    MODE = "aten"
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(64, 16, bias=False); self.A = torch.nn.Parameter(torch.randn(16)); self.dt = torch.nn.Parameter(torch.randn(16))
    def forward(self, g):
        x = self.l(g[0]) + self.dt
        if self.MODE == "aten": sp = F.softplus(x)
        elif self.MODE == "manual": sp = torch.relu(x) + torch.log(1.0 + torch.exp(-torch.abs(x)))
        else: sp = torch.log(1.0 + torch.exp(torch.clamp(x, max=10.0))) + torch.relu(x - 10.0)
        return -torch.exp(self.A) * sp
class LinSpM(LinSp): MODE = "manual"
class LinSpC(LinSp): MODE = "clamp"
P = {"linsp": LinSp, "linspm": LinSpM, "linspc": LinSpC, "sp": Sp, "exp": Ex, "log": Lg, "gate": Gate, "cumsum": Cumsum, "inv": Inv, "sel": Sel, "decay": Decay}
name = sys.argv[1]
m = P[name]().eval()
x = torch.rand(16, 8, 64)
path = CACHE / f"probe_{name}.aimodel"
ep = torch.export.export(m, (x,)).run_decompositions(get_decomp_table())
TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(cast_fp32_to_fp16(ep), input_names=["g"], output_names=["y"], entrypoint_name="main").to_coreai().save_asset(path, AIModelAssetMetadata())
with torch.no_grad(): ref = m(x).float().numpy()
async def run():
    mm = await AIModel.load(str(path), specialization_options=SpecializationOptions.cpu_only())
    f = mm.load_function("main")
    y = (await f({"g": NDArray(x.half().numpy())}, state={}))["y"].numpy().astype(np.float32)
    print(name, "OK maxdiff", np.abs(y - ref).max(), flush=True)
asyncio.run(run())
