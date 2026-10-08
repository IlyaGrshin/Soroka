"""GigaAM v3 e2e_rnnt decoder + joint step (the Core AI `gigaam_v3_e2e_rnnt_step_fp16.aimodel`) -> Core ML.

    uv run export_step.py        # -> out/step_fp16.mlpackage + .mlmodelc (functions decoder, joint; fp16, for CPU)

Same modules as ../export_rnnt.py (rnnt_common.Decoder: one explicit LSTM step with the joint's prediction linear;
rnnt_common.Joint: Linear(relu(enc + dec))) and the same IO as the Core AI step asset:
    decoder: token int32 [1,1], h fp16 [1,1,320], c fp16 [1,1,320] -> decoder_out fp16 [1,320], h_out, c_out
    joint:   encoder_frame fp16 [1,320], decoder_out fp16 [1,320]   -> token_logits fp16 [1,1025]
The app runs the hybrid decoder (joint in Swift from rnnt_step_weights.f16, LSTM step in the model), so only
`decoder` is on the hot path; `joint` re-scores near-ties.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402,F401  (sets HF_HOME)
import coremltools as ct  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rnnt_common import Decoder, Joint, load_asr  # noqa: E402

OUT = HERE / "out"
BLANK, D = 1024, 320


def convert(mod, example, inputs, outputs):
    with torch.no_grad():
        traced = torch.jit.trace(mod.eval(), example, check_trace=False)
    return ct.convert(traced, inputs=inputs, outputs=[ct.TensorType(n, dtype=np.float16) for n in outputs],
                      convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    asr, _ = load_asr()
    h = torch.zeros(1, 1, D)
    dec = convert(Decoder(asr), (torch.tensor([[BLANK]], dtype=torch.int32), h, h.clone()),
                  [ct.TensorType("token", shape=(1, 1), dtype=np.int32),
                   ct.TensorType("h", shape=(1, 1, D), dtype=np.float16),
                   ct.TensorType("c", shape=(1, 1, D), dtype=np.float16)],
                  ["decoder_out", "h_out", "c_out"])
    joint = convert(Joint(asr), (torch.randn(1, D), torch.randn(1, D)),
                    [ct.TensorType("encoder_frame", shape=(1, D), dtype=np.float16),
                     ct.TensorType("decoder_out", shape=(1, D), dtype=np.float16)],
                    ["token_logits"])
    desc = ct.utils.MultiFunctionDescriptor()
    for name, m in (("decoder", dec), ("joint", joint)):
        p = OUT / f"step_{name}.mlpackage"
        subprocess.run(["rm", "-rf", str(p)], check=True)
        m.save(str(p))
        desc.add_function(str(p), src_function_name="main", target_function_name=name)
    desc.default_function_name = "decoder"
    pkg = OUT / "step_fp16.mlpackage"
    subprocess.run(["rm", "-rf", str(pkg), str(OUT / "step_fp16.mlmodelc")], check=True)
    ct.utils.save_multifunction(desc, str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True, capture_output=True)
    size = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file())
    print(f"step_fp16.mlpackage {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
