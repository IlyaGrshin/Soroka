"""Debug: truncated (first L layers) fp16 asset with decode/verify/prefill_64/prefill_256; compare a
mixed scenario against PyTorch fp32 on one compute unit.  usage: debug_fns.py export L | run L [cpu|gpu]"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

import export as E
from common import *

L = int(sys.argv[2])
path = CACHE / f"dbgfns_l{L}.aimodel"
c = dict(text_config())
c["layer_types"] = c["layer_types"][:L]
kept = load_kept()
FN = ["decode", "verify", "prefill_64", "prefill_256"]
rng = np.random.default_rng(0)
toks = rng.integers(300, 70000, 300).tolist()
PLAN = [("prefill_64", 40), ("prefill_256", 100), ("verify", 8), ("decode", 1), ("decode", 1),
        ("prefill_64", 64), ("verify", 8)]


def torch_scenario():
    sd = load_text_state_dict()
    m = build_step(sd, c, kept, 1, True, False)
    st = {k: torch.zeros(v) for k, v in cache_shapes(c).items()}
    p, outs = 0, []
    for fn, n in PLAN:
        N, all_l, padded = E.FUNCTIONS[fn]
        E.set_fn(m, N, all_l, padded)
        ii = torch.zeros(1, N, dtype=torch.int32)
        ii[0, :n] = torch.tensor(toks[p:p + n])
        pp = torch.full((1, N), -1, dtype=torch.int32)
        pp[0, :n] = torch.arange(p, p + n)
        with torch.no_grad():
            o = m(ii, pp, *st.values())
        st["k_cache"][:, :, p:p + n] = o[1][:, :, :n]
        st["v_cache"][:, :, p:p + n] = o[2][:, :, :n]
        st["conv_state"], st["rec_state"] = o[3], o[4]
        outs.append((o[0][0].numpy(), o[4].numpy()))
        p += n
    return m, outs


if sys.argv[1] == "export":
    from coreai.runtime import AIModelAssetMetadata
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import TorchConverter, get_decomp_table
    m, outs = torch_scenario()
    np.save(CACHE / f"dbgfns_l{L}_ref.npy", np.array(outs, dtype=object), allow_pickle=True)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    for fn in FN:
        E.set_fn(m, *E.FUNCTIONS[fn])
        ep = torch.export.export(m, E.example(c, E.FUNCTIONS[fn][0])).run_decompositions(get_decomp_table())
        conv = conv.add_exported_program(cast_fp32_to_fp16(ep), input_names=E.INPUTS,
                                         output_names=E.OUTPUTS, entrypoint_name=fn)
    conv.to_coreai().save_asset(path, AIModelAssetMetadata())
    print("saved", path)
else:
    from rt import Model
    units = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    # our own file written by the export step above (trusted)
    ref = np.load(CACHE / f"dbgfns_l{L}_ref.npy", allow_pickle=True)

    async def main():
        m = await Model.load(path, units, FN)
        p = 0
        for (fn, n), (rl, rs) in zip(PLAN, ref):
            lg = (await m.step(fn, toks[p:p + n])).astype(np.float32)
            rl = rl[:n] if fn in ("verify", "decode") else rl
            cos = (lg * rl).sum(-1) / np.linalg.norm(lg, axis=-1) / np.linalg.norm(rl, axis=-1)
            agree = (lg.argmax(-1) == rl.argmax(-1)).mean()
            print(f"{fn:12s} n={n:3d} logits maxdiff {np.abs(lg - rl).max():.3f} cos {cos.min():.5f} "
                  f"argmax {agree:.2f} rec maxdiff {np.abs(m.np['rec_state'] - rs).max():.4f}", flush=True)
            p += n
    asyncio.run(main())
