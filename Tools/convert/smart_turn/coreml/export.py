"""Smart Turn v3.2 -> Core ML: the shipped end-of-turn model of the `core` pack (promoted from ../coreml_probe,
2026-10-09).

    uv run export.py        # -> out/smart_turn_v3_2_fp16.mlmodelc (+ .mlpackage) + out/mel_filters.f32, CPU parity vs ONNX fp32

From a worktree: SMART_TURN_OUT=<main checkout>/Tools/convert/smart_turn/out (weights_fp32.npz, reference.npz; both are
tracked in git, ../reference.py makes them).

Outputs (out/, gitignored) = models/smart_turn/ of the pack: the model (../model.py, same IO and name as the Core AI
asset it replaced in 0.2.5) and mel_filters.f32 (WhisperFeatureExtractor(chunk_length=8).mel_filters.T, float32 LE
[80, 201], = ../out/mel_filters.f32 from ../reference.py), which the Swift SmartTurnDetector front end loads:
    main(input_features fp16 [1,80,800]) -> prob fp16 [1,1]
fp16 compute and fp16 IO (the probe's `fp16io`: every one of the 113 ops on the ANE, 1.37 ms per call on M4; the
fp32 variant never reaches the ANE). Opset macOS 15; the `.mlmodelc` is compiled for macOS 26.0.
"""

import json
import subprocess
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import FRAMES, N_MELS, OUT as SRC_OUT  # noqa: E402
from model import load_model  # noqa: E402

OUT = HERE / "out"
NAME = "smart_turn_v3_2_fp16"
TARGET = ct.target.macOS15


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def write_mel_filters() -> None:
    from transformers import WhisperFeatureExtractor
    filters = WhisperFeatureExtractor(chunk_length=8).mel_filters.T.astype(np.float32)  # [80, 201]
    assert filters.shape == (N_MELS, 201)
    filters.astype("<f4").tofile(OUT / "mel_filters.f32")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    write_mel_filters()
    model = load_model()
    with torch.no_grad():
        traced = torch.jit.trace(model, (torch.zeros(1, N_MELS, FRAMES),))
    m = ct.convert(traced,
                   inputs=[ct.TensorType("input_features", shape=(1, N_MELS, FRAMES), dtype=np.float16)],
                   outputs=[ct.TensorType("prob", dtype=np.float16)],
                   convert_to="mlprogram", minimum_deployment_target=TARGET, compute_precision=ct.precision.FLOAT16)
    m.short_description = "Smart Turn v3.2 (fp16). main(input_features[1,80,800]) -> prob[1,1] = P(turn complete)"
    m.license = "BSD-2-Clause (pipecat-ai/smart-turn)"
    pkg, mlc = OUT / f"{NAME}.mlpackage", OUT / f"{NAME}.mlmodelc"
    subprocess.run(["rm", "-rf", str(pkg), str(mlc)], check=True)
    m.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT), "--platform", "macOS",
                    "--deployment-target", "26.0"], check=True, capture_output=True)
    (OUT / "sizes.json").write_text(json.dumps({NAME: {"mlpackage": du(pkg), "mlmodelc": du(mlc)}}, indent=1) + "\n")
    print(f"{NAME}: mlpackage {du(pkg) / 1e6:.2f} MB, mlmodelc {du(mlc) / 1e6:.2f} MB")

    # CPU parity (no ANE compile here) on the 46 reference clips vs the ONNX fp32 probabilities.
    ref = np.load(SRC_OUT / "reference.npz")
    names = sorted({k.split("/")[0] for k in ref.files})
    cm = ct.models.CompiledMLModel(str(mlc), compute_units=ct.ComputeUnit.CPU_ONLY)
    worst, agree = 0.0, 0
    for name in names:
        feed = {"input_features": ref[f"{name}/features"][None].astype(np.float16)}
        p = float(np.asarray(cm.predict(feed)["prob"]).reshape(-1)[0])
        q = float(ref[f"{name}/p_fp32"])
        worst = max(worst, abs(p - q))
        agree += (p > 0.7) == (q > 0.7)
    print(f"CPU fp16 vs ONNX fp32 ({len(names)} clips): max |dp| {worst:.3f}, decisions @0.7 equal {agree}/{len(names)}")


if __name__ == "__main__":
    main()
