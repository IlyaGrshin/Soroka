"""Export the Nemotron 3 Diarization streaming step to a Core AI .aimodel (one function `main`, static shapes).

    ../.venv/bin/python export.py --config low|offline|very_low|ultra_low --variant fp16|pal6

I/O (N = spkcache + fifo + chunk + right context of the config, e.g. low: 264 + 264 + 9 + 4 = 541):
    embeds [1, N, 512]  pre-encoded frames [cache | fifo | chunk | rc | zero padding]
    mask   [1, N]       1 on the valid prefix, 0 on padding
 →  probs  [1, 8·N, 8]  speaker probabilities at 10 ms (0 on padding)

pal6 = post-conversion `coreai_opt.coreai_utils.palettize_weights` (6-bit LUT, per-grouped-channel, group 16) on the
encoder weights only (RoPE tables, head and projection stay fp16; LUTs with NaN centroids are rejected → fp16;
shared pass: ../shared/palettize_pass.py).
Writes out/coreai/nemotron_diar_<config>_<variant>.aimodel + model.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from common import CONFIGS, HERE, OUT, latency_s, static_len
from nd_model import Step, StepANE, load_state

sys.path.insert(0, str(HERE.parent / "shared"))
from palettize_pass import fingerprint, palettize_program  # noqa: E402


def export_program(module, args):
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import get_decomp_table

    with torch.no_grad():
        ep = torch.export.export(module.eval(), args)
    ep = ep.run_decompositions(get_decomp_table())
    return cast_fp32_to_fp16(ep)


def metadata(config: str, variant: str, n: int):
    from coreai.runtime import AIModelAssetMetadata

    m = AIModelAssetMetadata()
    m.author = "NVIDIA (Nemotron 3 Diarization); converted for Soroka"
    m.license = "OpenMDW-1.1"
    m.model_description = (f"Nemotron 3 Diarization streaming step ({config}: N={n} encoder frames, {variant}). "
                           "embeds [1,N,512] + mask [1,N] -> probs [1,8N,8]. See model.json.")
    m.creation_date = int(time.time())
    return m


def write_model_json():
    d = OUT / "coreai"
    d.mkdir(parents=True, exist_ok=True)
    cfg = {k: dict(zip(("spkcache_len", "fifo_len", "chunk_len", "right_context", "update_period"), v),
                   static_frames=static_len(k), latency_s=round(latency_s(k), 2)) for k, v in CONFIGS.items()}
    j = {
        "model": "nvidia/Nemotron-3-Diarization (sha256 .nemo 867c53f5…)", "license": "OpenMDW-1.1",
        "sample_rate": 16000, "hop": 160, "n_fft": 512, "win_length": 400, "n_mels": 128, "preemphasis": 0.97,
        "log_guard": 2 ** -24, "normalize": "none", "center_pad": "zeros", "subsampling": 8, "d_model": 512,
        "num_speakers": 8,
        "files": {"window": "window.f32 [400] (bf16-rounded Hann from the checkpoint)",
                  "mel_filters": "mel_filters.f32 [128, 257]", "pre_encode": "pre_encode.f32 [512, 1024] (no bias)",
                  "silence": "silence.f32 [512] (learnable silence embedding for compressed cache slots)"},
        "speaker_cache": {"prediction_score_threshold": 0.25, "latest_frames_score_boost": 0.05,
                          "silence_frames_per_speaker": 1, "strong_boost_rate": 0.75, "weak_boost_rate": 1.5,
                          "min_positive_scores_rate": 0.5},
        "configs": cfg,
    }
    (d / "model.json").write_text(json.dumps(j, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="low", choices=list(CONFIGS))
    ap.add_argument("--variant", default="fp16", choices=("fp16", "pal6"))
    ap.add_argument("--layers", type=int, default=31, help="< 31: truncated graph for ANE placement experiments")
    ap.add_argument("--gelu", default="none", choices=("none", "tanh"))
    ap.add_argument("--rope", default="matmul", choices=("cat", "matmul"))
    ap.add_argument("--no-mask", action="store_true")
    ap.add_argument("--layout", default="ane", choices=("ane", "plain"),
                    help="ane: channels-first conv layout (nd_model.StepANE); plain: [1,N,C] (nd_model.Step)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    write_model_json()
    from coreai_torch import TorchConverter

    sd = load_state(OUT / "nemo_unpacked" / "model_weights.ckpt")
    n = static_len(args.config)
    step = Step(sd, n, layers=args.layers, gelu=args.gelu, rope=args.rope, use_mask=not args.no_mask).eval()
    module = StepANE(step).eval() if args.layout == "ane" else step
    t0 = time.time()
    ex = (torch.randn(1, n, 512), torch.ones(1, n))
    ep = export_program(module, ex)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    conv.add_exported_program(ep, input_names=["embeds", "mask"], output_names=["probs"], entrypoint_name="main")
    program = conv.to_coreai()
    print(f"[{args.config}] exported + converted in {time.time() - t0:.0f}s", flush=True)
    if args.variant == "pal6":
        skip = {fingerprint(t.numpy()) for t in (step.cos, step.sin, step.rot) + tuple(module.buffers())}
        skip |= {fingerprint(p.detach().numpy()) for m in (step.proj, step.hidden, step.spk) for p in m.parameters()
                 if p.dim() > 1}
        if args.layout == "ane":
            skip |= {fingerprint(p.detach().numpy()) for p in (module.proj_w, module.hid_w, module.spk_w)}
        program = palettize_program(program, "pal6", skip)
    path = OUT / "coreai" / f"nemotron_diar_{args.config}_{args.variant}{args.tag}.aimodel"
    if path.exists():
        path = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}.aimodel")
    program.save_asset(path, metadata(args.config, args.variant, n))
    print(f"saved {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
