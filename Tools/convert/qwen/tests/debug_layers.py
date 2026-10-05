"""Debug: export a truncated (first L layers) decode function and compare every output with
PyTorch on Core AI CPU (subprocess). usage: debug_layers.py export L variant | run L variant"""
import sys, asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from common import *
import export as E

L, variant = int(sys.argv[2]), sys.argv[3]
path = CACHE / f"dbg_l{L}_{variant}.aimodel"
c = dict(text_config()); c["layer_types"] = c["layer_types"][:L]
kept = load_kept()
ids = [1000 + 37 * i for i in range(12)]

def ref_roll():
    sd = load_text_state_dict()
    m = build_step(sd, c, kept, 1, True, False)
    if variant != "fp16": m = E.quantize(m, variant, c)
    st = {k: torch.zeros(v) for k, v in cache_shapes(c).items()}
    outs = []
    for t, i in enumerate(ids):
        with torch.no_grad():
            o = m(torch.tensor([[i]], dtype=torch.int32), torch.tensor([[t]], dtype=torch.int32), *st.values())
        st["k_cache"][:, :, t:t+1] = o[1]; st["v_cache"][:, :, t:t+1] = o[2]; st["conv_state"], st["rec_state"] = o[3], o[4]
        outs.append([x.numpy() for x in o])
    return m, outs

if sys.argv[1] == "export":
    from coreai_torch import TorchConverter, get_decomp_table
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai.runtime import AIModelAssetMetadata
    m, outs = ref_roll()
    ep = torch.export.export(m, E.example(c, 1)).run_decompositions(get_decomp_table())
    ep = cast_fp32_to_fp16(ep)
    np.save(CACHE / f"dbg_l{L}_{variant}_ref.npy", np.array(outs, dtype=object), allow_pickle=True)
    TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(ep, input_names=E.INPUTS, output_names=E.OUTPUTS, entrypoint_name="decode").to_coreai().save_asset(path, AIModelAssetMetadata())
    print("saved", path)
elif sys.argv[1] == "run":
    from rt import Model
    units = sys.argv[4] if len(sys.argv) > 4 else "cpu"
    ref = np.load(CACHE / f"dbg_l{L}_{variant}_ref.npy", allow_pickle=True)
    async def main():
        m = await Model.load(path, units, ["decode"])
        f = m.fns["decode"]
        for t, i in enumerate(ids):
            ins = {"input_ids": np.array([[i]], np.int32), "position_ids": np.array([[t]], np.int32), **{k: m.np[k] for k in m.shapes}}
            out = await f(ins)
            o = {k: v.numpy().astype(np.float32) for k, v in out.items()}
            r = dict(zip(E.OUTPUTS, ref[t]))
            print(t, " ".join(f"{k}:{np.abs(o[k]-r[k]).max():.3g}/{np.abs(r[k]).max():.3g}{'NaN' if np.isnan(o[k]).any() else ''}" for k in E.OUTPUTS))
            m.np["k_cache"][:, :, t:t+1] = o["new_k"]; m.np["v_cache"][:, :, t:t+1] = o["new_v"]
            m.np["conv_state"] = o["new_conv_state"].astype(np.float16); m.np["rec_state"] = o["new_rec_state"].astype(np.float16)
            m.np["k_cache"] = m.np["k_cache"].astype(np.float16); m.np["v_cache"] = m.np["v_cache"].astype(np.float16)
    asyncio.run(main())
if sys.argv[1] == "peek":
    from rt import Model
    ref = np.load(CACHE / f"dbg_l{L}_{variant}_ref.npy", allow_pickle=True)
    async def peek():
        m = await Model.load(path, "cpu", ["decode"])
        f = m.fns["decode"]
        ins = {"input_ids": np.array([[ids[0]]], np.int32), "position_ids": np.array([[0]], np.int32), **{k: m.np[k] for k in m.shapes}}
        out = await f(ins)
        o = out["new_rec_state"].numpy()[0].astype(np.float32); r = ref[0][4][0]
        print("rec err", np.abs(o-r).max(), "ref max", np.abs(r).max())
        print("o[0,:4,:4]", o[0,:4,:4]); print("r[0,:4,:4]", r[0,:4,:4])
        ratio = o[0] / np.where(np.abs(r[0])>1e-3, r[0], np.nan); print("ratio stats", np.nanmin(ratio), np.nanmax(ratio), np.nanmedian(ratio))
        o = out["new_conv_state"].numpy(); r = ref[0][3]
        print(o.shape, r.shape); print(o[0, :8, :]); print(r[0, :8, :])
        print("o last col first 8", o[0, :8, 2], "ref", r[0, :8, 2])
    asyncio.run(peek())
