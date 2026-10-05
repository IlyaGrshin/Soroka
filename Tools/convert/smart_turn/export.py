"""Export Smart Turn v3.2 to Core AI (coreai venv). Run reference.py (onnxruntime venv) first.

    SMART_TURN_OUT=<big dir> ../.venv/bin/python export.py [--variants fp16 fp32] [--check-only]

1. Rebuilds the PyTorch module from the fp32 ONNX weights and checks it against the ONNX
   reference probabilities (out/reference.npz).
2. Exports `main(input_features[1,80,800]) -> prob[1,1]`, static shape (ANE-eligible):
   out/smart_turn_v3_2_{variant}.aimodel + out/model.json.
"""

import argparse
import json
import time

import numpy as np
import torch

from common import FRAMES, MODEL_STEM, N_MELS, OUT, REPO, VERSION
from model import load_model


def torch_parity(model) -> float:
    ref = np.load(OUT / "reference.npz")
    names = sorted({k.split("/")[0] for k in ref.files})
    worst = 0.0
    with torch.no_grad():
        for name in names:
            p = float(model(torch.from_numpy(ref[f"{name}/features"])[None])[0, 0])
            worst = max(worst, abs(p - float(ref[f"{name}/p_fp32"])))
    print(f"torch rebuild vs ONNX fp32: max |Δp| = {worst:.2e} over {len(names)} clips")
    return worst


def convert(model, variant: str):
    from coreai.runtime import AIModelAssetMetadata
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import TorchConverter, get_decomp_table

    example = (torch.zeros(1, N_MELS, FRAMES),)
    with torch.no_grad():
        ep = torch.export.export(model, example)
    ep = ep.run_decompositions(get_decomp_table())
    if variant == "fp16":
        ep = cast_fp32_to_fp16(ep)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    conv.add_exported_program(ep, input_names=["input_features"], output_names=["prob"])
    program = conv.to_coreai()
    m = AIModelAssetMetadata()
    m.author = "Daily / pipecat-ai (smart-turn, BSD-2-Clause); converted for Soroka"
    m.license = "BSD-2-Clause"
    m.model_description = (
        f"Smart Turn {VERSION} end-of-turn classifier ({variant}). main(input_features[1,80,800]) -> prob[1,1] "
        "= P(turn complete). Features: Whisper log-mel of the last 8 s (zero-padded at start, waveform "
        "normalized to zero mean / unit variance over the window). See model.json.")
    m.creation_date = int(time.time())
    path = OUT / f"{MODEL_STEM}_{variant}.aimodel"
    program.save_asset(path, m)
    return path


def write_model_json(variants):
    spec = {
        "model": f"Smart Turn {VERSION}", "source": f"https://huggingface.co/{REPO}",
        "code": "https://github.com/pipecat-ai/smart-turn", "license": "BSD-2-Clause",
        "files": {v: f"{MODEL_STEM}_{v}.aimodel" for v in ("fp16", "fp32")
                  if v in variants or (OUT / f"{MODEL_STEM}_{v}.aimodel").exists()},
        "function": "main",
        "inputs": {"input_features": {"shape": [1, N_MELS, FRAMES], "dtype": "float16 (fp16) / float32 (fp32)"}},
        "outputs": {"prob": {"shape": [1, 1], "meaning": "sigmoid P(turn complete)"}},
        "frontend": {
            "window": "last 8 s (128000 samples); shorter audio zero-padded at the START",
            "normalize": "x = (x - mean) / sqrt(var + 1e-7) over the padded window",
            "stft": "n_fft 400, hop 160, periodic Hann, center reflect pad 200, power 2, last frame dropped",
            "mel": "80 slaney mel filters (mel_filters.f32, [80, 201] row-major)",
            "log": "log10(max(m, 1e-10)); floor = max - 8; (x + 4) / 4",
        },
    }
    (OUT / "model.json").write_text(json.dumps(spec, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["fp16", "fp32"], choices=["fp16", "fp32"])
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    model = load_model()
    assert torch_parity(model) < 1e-4
    if args.check_only:
        return
    for variant in args.variants:
        t0 = time.time()
        path = convert(model, variant)
        print(f"[{variant}] {path.name} in {time.time() - t0:.1f}s")
    write_model_json(args.variants)


if __name__ == "__main__":
    main()
