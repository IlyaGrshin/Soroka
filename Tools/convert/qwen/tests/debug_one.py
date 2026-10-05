"""Debug: single-function asset (first L layers, fp16) vs PyTorch fp32.
usage: debug_one.py export L FN | run L FN [cpu|gpu]"""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
import export as E
from common import *

L, FN = int(sys.argv[2]), sys.argv[3]
import os
LT = os.environ.get("LT")          # optional: "full" / "linear" -> L layers of only that kind
tag = f"dbg1_l{L}{LT or ''}_{FN}"
path = CACHE / f"{tag}.aimodel"
c = dict(text_config())
c["layer_types"] = [f"{LT}_attention"] * L if LT else c["layer_types"][:L]
kept = load_kept()
N, all_l, padded = E.FUNCTIONS[FN]
n = N if not padded else N - 13            # padded call exercises the -1 positions
toks = np.random.default_rng(0).integers(300, 70000, n).tolist()

def inputs():
    ii = np.zeros((1, N), np.int32); ii[0, :n] = toks
    pp = np.full((1, N), -1, np.int32); pp[0, :n] = np.arange(n)
    return ii, pp

if sys.argv[1] == "export":
    from coreai.runtime import AIModelAssetMetadata
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import TorchConverter, get_decomp_table
    m = build_step(load_text_state_dict(), c, kept, N, all_l, padded)
    ii, pp = inputs()
    z = [torch.zeros(s) for s in cache_shapes(c).values()]
    with torch.no_grad():
        o = m(torch.from_numpy(ii), torch.from_numpy(pp), *z)
    np.savez(CACHE / f"{tag}_ref.npz", **{k: v.numpy() for k, v in zip(E.OUTPUTS, o)})
    ep = torch.export.export(m, E.example(c, N)).run_decompositions(get_decomp_table())
    TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        cast_fp32_to_fp16(ep), input_names=E.INPUTS, output_names=E.OUTPUTS, entrypoint_name=FN
    ).to_coreai().save_asset(path, AIModelAssetMetadata())
    print("saved", path)
else:
    from rt import Model
    units = sys.argv[4] if len(sys.argv) > 4 else "cpu"
    ref = np.load(CACHE / f"{tag}_ref.npz")
    async def main():
        m = await Model.load(path, units, [FN])
        print("loaded", flush=True)
        f = m.fns[FN]
        ii, pp = inputs()
        out = await f({"input_ids": ii, "position_ids": pp, **m.np})
        for k in E.OUTPUTS:
            o = out[k].numpy().astype(np.float32); r = ref[k]
            if k in ("new_k", "new_v"): o, r = o[:, :, :n], r[:, :, :n]
            print(f"{k}: maxdiff {np.abs(o - r).max():.4f} / ref max {np.abs(r).max():.3f}", flush=True)
    asyncio.run(main())
