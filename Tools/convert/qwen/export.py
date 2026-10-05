"""Export the vocab-trimmed Qwen3.5-0.8B to one Core AI asset with static-shape functions.

    uv run export.py [--variants int4] [--functions decode verify prefill_64 prefill_256 prefill_1024]

Functions (weights shared inside the asset; one exported program per static N):
  decode        N=1    logits [1,1,V]  (recurrent GDN step)
  verify        N=8    logits [1,8,V]  (speculative verification; recurrent GDN, unrolled)
  prefill_<N>   N=64/256/1024, padded (position_id -1), logits [1,1,V] of the last valid token
                (chunkwise-parallel GDN, chunk 64)
Variants: int4 = int4 per-block-32 weight-only Linear layers + int8 per-block-32 symmetric tied
embedding/lm_head (the embedding gathers rows of the same int8 table);
fp16 = reference (not built by default: disk budget, parity runs against PyTorch).
"""

import argparse
import json
import time

import torch
from coreai.runtime import AIModelAssetMetadata
from coreai_opt import ExportBackend
from coreai_opt.casting import cast_fp32_to_fp16
from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table

from common import (CTX, OUT, PREFILL_BUCKETS, REPO_ID, REVISION, STEM, VERIFY_N, build_step,
                    cache_shapes, load_kept, load_text_state_dict, text_config)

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
    q = Quantizer(m, cfg)
    q.prepare(example_inputs=example(c, 1))
    return q.finalize(backend=ExportBackend.CoreAI).eval()


def set_fn(m, n, all_logits, padded):
    m.n, m.all_logits, m.padded = n, all_logits, padded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["int8"], choices=["int4", "int8", "fp16"])
    ap.add_argument("--functions", nargs="+", default=["decode", "prefill_64"], choices=list(FUNCTIONS))
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    c = text_config()
    kept = load_kept()
    for variant in args.variants:
        t0 = time.time()
        sd = load_text_state_dict()
        m = build_step(sd, c, kept, 1, True, False)
        del sd
        m = quantize(m, variant, c)
        for fn in args.functions:
            conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
            n, all_logits, padded = FUNCTIONS[fn]
            set_fn(m, n, all_logits, padded)
            t1 = time.time()
            with torch.no_grad():
                ep = torch.export.export(m, example(c, n))
            ep = ep.run_decompositions(get_decomp_table())
            ep = cast_fp32_to_fp16(ep)
            conv = conv.add_exported_program(ep, input_names=INPUTS, output_names=OUTPUTS,
                                             entrypoint_name=fn)
            print(f"[{variant}] traced {fn} (N={n}) in {time.time() - t1:.0f}s", flush=True)
            prog = conv.to_coreai()
            path = OUT / f"{STEM}_{variant}{args.suffix}_{fn}.aimodel"
            md = AIModelAssetMetadata()
            md.author = "Alibaba Qwen team; vocab-trimmed (RU+EN) and converted for Soroka"
            md.license = "Apache-2.0"
            md.model_description = (
                f"Qwen3.5-0.8B instruct text decoder ({variant}), vocabulary trimmed to {len(kept)} "
                f"tokens (RU+EN; use tokenizer.json / vocab_map.json from the same folder). Functions "
                f"{', '.join(args.functions)}; explicit caches, ctx {CTX}. See model.json. "
                f"Source: https://huggingface.co/{REPO_ID} (revision {REVISION})")
            md.creation_date = int(time.time())
            prog.save_asset(path, md)
            print(f"[{variant}] saved {path.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
