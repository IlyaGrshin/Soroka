"""Export the vocab-trimmed Qwen3.5-0.8B to one Core AI asset with static-shape functions.

    uv run export.py [--variant int8|int4|fp16] [--functions decode verify prefill_64 ...]

Functions (one exported program per static N, all in ONE asset; Core AI de-duplicates the
weights, so extra functions cost ~nothing on disk):
  decode        N=1    logits [1,1,V]   recurrent GDN step
  verify        N=8    logits [1,8,V]   all positions (teacher forcing / speculative verify)
  prefill_<N>   N=64/256/1024, padded with position_id -1, logits [1,1,V] of the last valid token
                (chunkwise-parallel GDN, chunk 64)
Variants:
  int8 (ship): int8 per-block-32 symmetric weight-only on every Linear and the tied
               embedding/lm_head (the embedding gathers rows of the same int8 table)
  int4       : GPTQ int4 per-block-32 transformer Linears (.cache/gptq_int4.pt) + int8 head
  fp16       : reference
GDN `a_w` (16x1025, dt_bias folded in) stays fp16 in every variant.
"""

import argparse
import time

import torch
from coreai.runtime import AIModelAssetMetadata
from coreai_opt import ExportBackend
from coreai_opt.casting import cast_fp32_to_fp16
from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table

from common import (CACHE, CTX, OUT, PREFILL_BUCKETS, REPO_ID, REVISION, STEM, VERIFY_N,
                    build_step, cache_shapes, load_kept, load_text_state_dict, text_config)

FUNCTIONS = {"decode": (1, True, False), "verify": (VERIFY_N, True, False),
             **{f"prefill_{n}": (n, False, True) for n in PREFILL_BUCKETS}}
INPUTS = ["input_ids", "position_ids", "k_cache", "v_cache", "conv_state", "rec_state"]
OUTPUTS = ["logits", "new_k", "new_v", "new_conv_state", "new_rec_state"]


def example(c, n):
    sh = cache_shapes(c)
    return (torch.zeros(1, n, dtype=torch.int32), torch.arange(n, dtype=torch.int32)[None],
            *(torch.zeros(sh[k]) for k in ("k_cache", "v_cache", "conv_state", "rec_state")))


def int8_block_spec(presets):
    g = presets.w4_per_block(block_size=32).global_config
    spec = g.op_state_spec["weight"]
    g.op_state_spec["weight"] = type(spec)(**{**spec.__dict__, "dtype": torch.int8})
    return g


def quantize(m, variant, c):
    if variant == "fp16":
        return m
    presets = QuantizerConfig.presets
    cfg = presets.w4_per_block(block_size=32, execution_mode=ExecutionMode.EAGER)
    if variant == "int8":
        cfg.global_config = int8_block_spec(presets)
    cfg.module_name_configs["lm_head"] = int8_block_spec(presets)
    if variant == "int4":
        g = torch.load(CACHE / "gptq_int4.pt", weights_only=True)
        with torch.no_grad():
            for k, w in g["weights"].items():
                m.get_submodule(k.removesuffix(".weight")).weight.copy_(w)
    q = Quantizer(m, cfg)
    q.prepare(example_inputs=example(c, 1))
    m = q.finalize(backend=ExportBackend.CoreAI).eval()
    if variant == "int4":
        # GPTQ weights already sit on an int4 grid, but coreai-opt recomputes the scale from the
        # block absmax (absmax / 7.5); write GPTQ's own integers + scales into the buffers.
        for k, r in g["ranges"].items():
            p = m.get_submodule(k).parametrizations.weight[0]
            s = (r / 7.5).clamp(min=1e-10)
            w = g["weights"][k + ".weight"]
            qd = torch.clamp(torch.round(w.reshape(w.shape[0], -1, 32) / s[..., None]), -8, 7)
            p.quantized_data.copy_(qd.reshape(w.shape).to(p.quantized_data.dtype))
            p.scale.copy_(s.reshape(p.scale.shape).to(p.scale.dtype))
    return m


def set_fn(m, n, all_logits, padded):
    m.n, m.all_logits, m.padded = n, all_logits, padded


def asset_path(variant):
    return OUT / f"{STEM}_{variant}.aimodel"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="int8", choices=["int8", "int4", "fp16"])
    ap.add_argument("--functions", nargs="+", default=list(FUNCTIONS), choices=list(FUNCTIONS))
    args = ap.parse_args()
    c = text_config()
    kept = load_kept()
    t0 = time.time()
    m = build_step(load_text_state_dict(), c, kept, 1, True, False)
    m = quantize(m, args.variant, c)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    for fn in args.functions:
        n, all_logits, padded = FUNCTIONS[fn]
        set_fn(m, n, all_logits, padded)
        t1 = time.time()
        with torch.no_grad():
            ep = torch.export.export(m, example(c, n))
        ep = cast_fp32_to_fp16(ep.run_decompositions(get_decomp_table()))
        conv = conv.add_exported_program(ep, input_names=INPUTS, output_names=OUTPUTS,
                                         entrypoint_name=fn)
        print(f"[{args.variant}] traced {fn} (N={n}) in {time.time() - t1:.0f}s", flush=True)
    prog = conv.to_coreai()
    md = AIModelAssetMetadata()
    md.author = "Alibaba Qwen team; vocab-trimmed (RU+EN) and converted for Soroka"
    md.license = "Apache-2.0"
    md.model_description = (
        f"Qwen3.5-0.8B instruct text decoder ({args.variant}), vocabulary trimmed to {len(kept)} "
        f"tokens (RU+EN; use tokenizer.json / vocab_map.json from the same folder). Functions "
        f"{', '.join(args.functions)}; explicit caches, ctx {CTX}. See model.json. "
        f"Source: https://huggingface.co/{REPO_ID} (revision {REVISION})")
    md.creation_date = int(time.time())
    path = asset_path(args.variant)
    prog.save_asset(path, md)
    print(f"[{args.variant}] saved {path.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
