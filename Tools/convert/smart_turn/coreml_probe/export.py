"""Probe: Smart Turn v3.2 -> Core ML .mlpackage (mlprogram, macOS 15 opset) for the macOS 26 question.

    uv run export.py        # -> out/smart_turn_v3_2_{fp16,fp32,fp16io}.mlpackage + .mlmodelc, out/sizes.json

Same PyTorch module as the Core AI exporter of that time (../model.py, weights from ../out/weights_fp32.npz) and the
same IO as its smart_turn_v3_2_fp16 asset: main(input_features[1,80,800]) -> prob[1,1]. Variants:
  fp16   - fp16 compute, fp32 IO (casts inside)
  fp16io - fp16 compute and fp16 IO (like that asset; avoids the IO casts on the ANE)
  fp32   - fp32 reference (CPU/GPU only)
coremlcompiler only produces .mlmodelc (MIL -> espresso-style bundle); the ANE compile happens at MLModel load.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import FRAMES, N_MELS, OUT as SRC_OUT  # noqa: E402
from model import load_model  # noqa: E402

OUT = HERE / "out"
TARGET = ct.target.macOS15


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def torch_parity(model) -> float:
    ref = np.load(SRC_OUT / "reference.npz")
    names = sorted({k.split("/")[0] for k in ref.files})
    worst = 0.0
    with torch.no_grad():
        for name in names:
            p = float(model(torch.from_numpy(ref[f"{name}/features"])[None])[0, 0])
            worst = max(worst, abs(p - float(ref[f"{name}/p_fp32"])))
    return worst


def main() -> None:
    OUT.mkdir(exist_ok=True)
    model = load_model()
    print(f"torch rebuild vs ONNX fp32: max |dp| = {torch_parity(model):.2e}")
    with torch.no_grad():
        traced = torch.jit.trace(model, (torch.zeros(1, N_MELS, FRAMES),))
    variants = {
        "fp32": (ct.precision.FLOAT32, np.float32),
        "fp16": (ct.precision.FLOAT16, np.float32),
        "fp16io": (ct.precision.FLOAT16, np.float16),
    }
    sizes = {}
    for name, (prec, io) in variants.items():
        t0 = time.time()
        m = ct.convert(
            traced,
            inputs=[ct.TensorType("input_features", shape=(1, N_MELS, FRAMES), dtype=io)],
            outputs=[ct.TensorType("prob", dtype=io)],
            convert_to="mlprogram",
            minimum_deployment_target=TARGET,
            compute_precision=prec,
        )
        m.short_description = (f"Smart Turn v3.2 ({name}). main(input_features[1,80,800]) -> prob[1,1] "
                               "= P(turn complete)")
        m.license = "BSD-2-Clause (pipecat-ai/smart-turn)"
        pkg = OUT / f"smart_turn_v3_2_{name}.mlpackage"
        subprocess.run(["rm", "-rf", str(pkg), str(OUT / f"smart_turn_v3_2_{name}.mlmodelc")], check=True)
        m.save(str(pkg))
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True, capture_output=True)
        mlc = OUT / f"smart_turn_v3_2_{name}.mlmodelc"
        ops: dict[str, int] = {}
        for op in m._mil_program.functions["main"].operations:
            ops[op.op_type] = ops.get(op.op_type, 0) + 1
        sizes[name] = {"mlpackage": du(pkg), "mlmodelc": du(mlc), "ops": ops}
        print(f"{name:7s} converted in {time.time() - t0:.1f}s  mlpackage {du(pkg)/1e6:.2f} MB  "
              f"mlmodelc {du(mlc)/1e6:.2f} MB  ops {sum(v for k, v in ops.items() if k != 'const')}")
    (OUT / "sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")


if __name__ == "__main__":
    main()
