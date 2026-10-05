"""Bisect the GDN N>1 load crash on Core AI CPU. usage: probe_gdn.py VARIANT (export + run once)
variants: full | noconv | norec | convonly | recongly"""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, torch.nn.functional as F
import common as C
from coreai.runtime import AIModelAssetMetadata, AIModel, NDArray, SpecializationOptions
from coreai_opt.casting import cast_fp32_to_fp16
from coreai_torch import TorchConverter, get_decomp_table

V = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
torch.manual_seed(0)
c = C.text_config()

class P(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.g = C.GDN(c)
        for p in s.g.parameters(): torch.nn.init.normal_(p, std=0.02)
    def forward(s, x, conv_state, rec_state):
        g = s.g
        if V == "convonly":
            qkv = g.in_proj_qkv(x)
            xc = torch.cat([conv_state, qkv.transpose(0, 1)], dim=1)
            acc = xc[:, 0:N] * g.conv_w[:, 0:1]
            for j in range(1, g.K): acc = acc + xc[:, j:j + N] * g.conv_w[:, j:j + 1]
            return acc, xc[:, N:N + 3], rec_state * 1
        if V == "reconly":
            q = x[:, :2048].reshape(N, 16, 128); k = x[:, 2048:4096].reshape(N, 16, 128); v = x[:, 4096:6144].reshape(N, 16, 128)
            b = x[:, :16]; a = x[:, 16:32]
            o, S = C.gdn_recurrent(C.l2n(q), C.l2n(k), v, -torch.sigmoid(a), torch.sigmoid(b), rec_state)
            return o, conv_state * 1, S
        flags = set(V.split("-")[1:])       # e.g. full-noconv-nonorm-nosoftplus
        nh, dk, dv = 16, 128, 128
        qkv = g.in_proj_qkv(x)
        z = g.in_proj_z(x).view(N, nh, dv)
        b = g.in_proj_b(x); a = g.in_proj_a(x)
        if "noconv" in flags:
            y = qkv; new_conv = conv_state * 1
        else:
            xc = torch.cat([conv_state, qkv.transpose(0, 1)], dim=1)
            acc = xc[:, 0:N] * g.conv_w[:, 0:1]
            for j in range(1, g.K): acc = acc + xc[:, j:j + N] * g.conv_w[:, j:j + 1]
            y = F.silu(acc).transpose(0, 1); new_conv = xc[:, N:N + 3]
        q = y[:, :2048].reshape(N, nh, dk); k = y[:, 2048:4096].reshape(N, nh, dk); v = y[:, 4096:].reshape(N, nh, dv)
        q = C.l2n(q) * (dk ** -0.5); k = C.l2n(k)
        beta = torch.sigmoid(b)
        if "nosoftplus" in flags: gg = -torch.sigmoid(a)
        elif "spdt" in flags: gg = -C.softplus(a + g.dt_bias)
        elif "spA" in flags: gg = -torch.exp(g.A_log) * C.softplus(a)
        elif "linbias" in flags: gg = -torch.exp(g.A_log) * C.softplus(F.linear(x, g.in_proj_a.weight, g.dt_bias))
        elif "aug" in flags:
            xa = torch.cat([x, torch.ones(N, 1, dtype=x.dtype)], 1)
            wa = torch.cat([g.in_proj_a.weight, g.dt_bias[:, None]], 1)
            gg = -torch.exp(g.A_log) * C.softplus(F.linear(xa, wa))
        elif "sub" in flags: gg = -torch.exp(g.A_log) * C.softplus(a - (-g.dt_bias))
        elif "sponly" in flags: gg = -C.softplus(a)
        else: gg = -torch.exp(g.A_log) * F.softplus(a + g.dt_bias)
        o, S = C.gdn_recurrent(q, k, v, gg, beta, rec_state)
        if "nonorm" not in flags:
            o = C.rms(o, g.norm_w, g.eps, plus_one=False) * F.silu(z)
        return g.out_proj(o.reshape(N, nh * dv)), new_conv, S
m = P().eval()
D = 6144 if V == "reconly" else 1024
ex = (torch.randn(N, D) * 0.5, torch.randn(6144, 3) * 0.5, torch.randn(16, 128, 128) * 0.1)
path = C.CACHE / f"probe_gdn_{V}_{N}.aimodel"
ep = torch.export.export(m, ex).run_decompositions(get_decomp_table())
TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(cast_fp32_to_fp16(ep), input_names=["x", "cs", "rs"], output_names=["o", "ncs", "nrs"], entrypoint_name="main").to_coreai().save_asset(path, AIModelAssetMetadata())
with torch.no_grad(): ref = [t.numpy() for t in m(*ex)]
async def run():
    mm = await AIModel.load(str(path), specialization_options=SpecializationOptions.cpu_only())
    print("loaded", flush=True)
    f = mm.load_function("main")
    out = await f({k: NDArray(t.half().numpy()) for k, t in zip(["x", "cs", "rs"], ex)}, state={})
    print(V, N, "OK", [float(np.abs(out[k].numpy().astype(np.float32) - r).max()) for k, r in zip(["o", "ncs", "nrs"], ref)], flush=True)
asyncio.run(run())
