"""Silero VAD v6 -> Core ML, production asset of the macOS 26 path (promoted from ../coreml_probe, 2026-10-09).

    uv run export.py            # -> out/silero_vad_v6_fp32_explicit.mlmodelc (+ .mlpackage), parity vs silero_vad.jit

Same network and IO as the shipped Core AI asset `silero_vad_v6_fp32_explicit.aimodel` (../export.py `explicit`,
../common.py), same base name so `ModelRuntime.asset(for:)` finds it next to the `.aimodel`:
    main(audio f32 [1,576], state_in f32 [2,1,128]) -> prob f32 [1,1], state_out f32 [2,1,128]
fp32 weights and compute (the probe: palettized or fp16 variants move probabilities on real speech; Core ML keeps
the model on the CPU anyway, 39-46 us per window). Opset macOS 15; the `.mlmodelc` is compiled for macOS 26.0.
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
from common import INPUT_LEN, STATE_SHAPE, WINDOW, ExplicitState, SileroVAD16k, jit_probs, load_jit  # noqa: E402

from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.frontend.torch.ops import _get_inputs  # noqa: E402
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op  # noqa: E402

OUT = HERE / "out"
NAME = "silero_vad_v6_fp32_explicit"
TARGET = ct.target.macOS15


# The traced nn.LSTMCell lowers to aten::unsafe_chunk, which coremltools 9.0 has no converter for; it is
# chunk(x, chunks, dim) without the copy guarantee: an equal-size split.
@register_torch_op
def unsafe_chunk(context, node):
    x, chunks, dim = _get_inputs(context, node, expected=3)
    chunks, dim = int(chunks.val), int(dim.val)
    total = x.shape[dim]
    assert total % chunks == 0, (total, chunks)
    res = mb.split(x=x, split_sizes=[total // chunks] * chunks, axis=dim, name=node.name)
    context.add(res, torch_name=node.name)


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def main() -> None:
    OUT.mkdir(exist_ok=True)
    jit = load_jit()
    module = ExplicitState(SileroVAD16k(jit).eval()).eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, (torch.zeros(1, INPUT_LEN), torch.zeros(STATE_SHAPE)))
    m = ct.convert(traced,
                   inputs=[ct.TensorType("audio", shape=(1, INPUT_LEN)), ct.TensorType("state_in", shape=STATE_SHAPE)],
                   outputs=[ct.TensorType("prob"), ct.TensorType("state_out")],
                   convert_to="mlprogram", minimum_deployment_target=TARGET, compute_precision=ct.precision.FLOAT32)
    m.short_description = ("Silero VAD v6 16 kHz (fp32), explicit state. "
                           "main(audio[1,576], state_in[2,1,128]) -> prob[1,1], state_out[2,1,128]")
    m.license = "MIT (snakers4/silero-vad)"
    pkg, mlc = OUT / f"{NAME}.mlpackage", OUT / f"{NAME}.mlmodelc"
    subprocess.run(["rm", "-rf", str(pkg), str(mlc)], check=True)
    m.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT), "--platform", "macOS",
                    "--deployment-target", "26.0"], check=True, capture_output=True)
    sizes = {NAME: {"mlpackage": du(pkg), "mlmodelc": du(mlc)}}
    (OUT / "sizes.json").write_text(json.dumps(sizes, indent=1) + "\n")
    print(f"{NAME}: mlpackage {du(pkg) / 1e6:.2f} MB, mlmodelc {du(mlc) / 1e6:.2f} MB")

    # Parity on a synthetic 20 s signal (speech-like chirps + noise + silence) against the original JIT, streamed.
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 20) / 16000
    audio = (0.2 * np.sin(2 * np.pi * (150 + 100 * np.sin(3 * t)) * t) * (np.sin(0.7 * t) > 0)
             + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    ref = jit_probs(jit, audio).numpy()
    cm = ct.models.CompiledMLModel(str(mlc), compute_units=ct.ComputeUnit.CPU_ONLY)
    state = np.zeros(STATE_SHAPE, np.float32)
    padded = np.concatenate([np.zeros(INPUT_LEN - WINDOW, np.float32), audio])
    got = []
    for i in range(len(ref)):
        out = cm.predict({"audio": padded[None, i * WINDOW: i * WINDOW + INPUT_LEN].copy(), "state_in": state})
        state = np.asarray(out["state_out"], np.float32).copy()
        got.append(float(np.asarray(out["prob"]).reshape(-1)[0]))
    print(f"parity vs silero_vad.jit ({len(ref)} windows): max |dp| {np.abs(np.array(got) - ref).max():.2e}")


if __name__ == "__main__":
    main()
