"""Probe: export Silero VAD v6 (16 kHz, explicit state) to Core ML .mlpackage (mlprogram).

    uv run export.py            # -> out/*.mlpackage, out/*.mlmodelc, out/sizes.json

Same network and IO as the explicit-state Core AI asset of that time (../common.py ExplicitState):
  main(audio[1,576] f32, state_in[2,1,128] f32) -> prob[1,1] f32, state_out[2,1,128] f32
Deployment target macOS 15 (iOS 18 opset), so the packages also load on macOS 26.
Variants: fp32, fp16 (compute precision; IO stays fp32), palettized 8/6-bit k-means
(from fp16; STFT basis optionally excluded), and mode="unique" on already-clustered weights.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import INPUT_LEN, STATE_SHAPE, ExplicitState, SileroVAD16k, load_jit  # noqa: E402

from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.frontend.torch.ops import _get_inputs  # noqa: E402
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op  # noqa: E402

OUT = HERE / "out"


# The traced nn.LSTMCell lowers to aten::unsafe_chunk, which coremltools 9.0 has no converter
# for; it is chunk(x, chunks, dim) without the copy guarantee: an equal-size split.
@register_torch_op
def unsafe_chunk(context, node):
    x, chunks, dim = _get_inputs(context, node, expected=3)
    chunks, dim = int(chunks.val), int(dim.val)
    total = x.shape[dim]
    assert total % chunks == 0, (total, chunks)
    res = mb.split(x=x, split_sizes=[total // chunks] * chunks, axis=dim, name=node.name)
    context.add(res, torch_name=node.name)

TARGET = ct.target.macOS15


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def convert(precision) -> ct.models.MLModel:
    module = ExplicitState(SileroVAD16k(load_jit()).eval()).eval()
    example = (torch.zeros(1, INPUT_LEN), torch.zeros(STATE_SHAPE))
    with torch.no_grad():
        traced = torch.jit.trace(module, example)
    return ct.convert(
        traced,
        inputs=[ct.TensorType("audio", shape=(1, INPUT_LEN)),
                ct.TensorType("state_in", shape=STATE_SHAPE)],
        outputs=[ct.TensorType("prob"), ct.TensorType("state_out")],
        convert_to="mlprogram",
        minimum_deployment_target=TARGET,
        compute_precision=precision,
    )


def basis_conv_names(m: ct.models.MLModel) -> list[str]:
    """Names of the conv ops whose weight is the 258x1x256 STFT basis."""
    names = []
    for op in m._mil_program.functions["main"].operations:
        if op.op_type == "conv" and tuple(op.inputs["weight"].shape) == (258, 1, 256):
            names.append(op.name)
    return names


def main() -> None:
    OUT.mkdir(exist_ok=True)
    models: dict[str, ct.models.MLModel] = {}
    t0 = time.time()
    models["fp32"] = convert(ct.precision.FLOAT32)
    models["fp16"] = convert(ct.precision.FLOAT16)
    print(f"converted fp32+fp16 in {time.time() - t0:.1f}s")
    fp16 = models["fp16"]
    skip = basis_conv_names(fp16)
    print("STFT basis conv ops:", skip)

    def pal(nbits: int, keep_basis: bool, mode="kmeans", src=fp16):
        g = cto.OpPalettizerConfig(mode=mode, nbits=nbits if mode != "unique" else None,
                                   granularity="per_tensor", weight_threshold=512)
        cfg = cto.OptimizationConfig(global_config=g,
                                     op_name_configs={n: None for n in skip} if keep_basis else {})
        return cto.palettize_weights(src, cfg)

    models["pal8"] = pal(8, keep_basis=True)
    models["pal6"] = pal(6, keep_basis=True)
    models["pal8_all"] = pal(8, keep_basis=False)
    models["pal6_all"] = pal(6, keep_basis=False)
    # "unique" on already-clustered weights: decompress the 6-bit model back to dense fp16
    # (<=64 distinct values per tensor) and let palettize_weights rediscover the LUT.
    dense = cto.decompress_weights(models["pal6"])
    models["unique6"] = pal(0, keep_basis=True, mode="unique", src=dense)

    sizes = {}
    for name, m in models.items():
        pkg = OUT / f"silero_vad_v6_{name}.mlpackage"
        subprocess.run(["rm", "-rf", str(pkg)], check=True)
        m.short_description = (f"Silero VAD v6 16 kHz ({name}), explicit state. "
                               "main(audio[1,576], state_in[2,1,128]) -> prob[1,1], state_out[2,1,128]")
        m.license = "MIT (snakers4/silero-vad)"
        m.save(str(pkg))
        subprocess.run(["rm", "-rf", str(OUT / f"silero_vad_v6_{name}.mlmodelc")], check=True)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)],
                       check=True, capture_output=True)
        mlc = OUT / f"silero_vad_v6_{name}.mlmodelc"
        w = pkg / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
        sizes[name] = {"mlpackage": du(pkg), "weight_bin": du(w), "mlmodelc": du(mlc)}
        print(f"{name:9s} mlpackage {du(pkg)/1024:7.1f} KiB  weight.bin {du(w)/1024:7.1f} KiB  "
              f"mlmodelc {du(mlc)/1024:7.1f} KiB")
    (OUT / "sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")


if __name__ == "__main__":
    main()
