"""Export Silero VAD v6 (16 kHz) to Core AI .aimodel assets.

    uv run export.py [--variants fp16 int8 fp32] [--modes stateful explicit]

Writes to out/:
  silero_vad_v6_{variant}.aimodel           mode `stateful` (recommended; fp32 on cpuOnly):
        main(audio[1,576]) -> prob[1,1]; mutable state `state` [2,1,128]
  silero_vad_v6_{variant}_explicit.aimodel  mode `explicit`:
        main(audio[1,576], state_in[2,1,128]) -> (prob[1,1], state_out[2,1,128])
  model.json                                IO contract for the Swift side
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

from common import (
    CONTEXT, INPUT_LEN, MODEL_STEM, OUT, SAMPLE_RATE, STATE_SHAPE, WINDOW,
    ExplicitState, MutableState, SileroVAD16k, load_jit,
)

VARIANTS = ("fp16", "int8", "fp32")
MODES = ("stateful", "explicit")


def build(mode: str, variant: str):
    core = SileroVAD16k(load_jit()).eval()
    module = (MutableState if mode == "stateful" else ExplicitState)(core).eval()
    example = (torch.zeros(1, INPUT_LEN),) if mode == "stateful" else (
        torch.zeros(1, INPUT_LEN), torch.zeros(STATE_SHAPE))
    if variant == "int8":  # weight-only per-channel int8 (activations stay fp16)
        q = Quantizer(module, QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER))
        q.prepare(example_inputs=example)
        module = q.finalize(backend=ExportBackend.CoreAI).eval()
        # The fixed STFT basis is a buffer, not a weight: it stays fp16.
    return module, example


def convert(mode: str, module, example, variant: str):
    with torch.no_grad():
        ep = torch.export.export(module, example)
    ep = ep.run_decompositions(get_decomp_table())
    if variant != "fp32":
        ep = cast_fp32_to_fp16(ep)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    if mode == "stateful":
        conv.add_exported_program(ep, input_names=["audio"], output_names=["prob"],
                                  state_names=["state"])
    else:
        conv.add_exported_program(ep, input_names=["audio", "state_in"],
                                  output_names=["prob", "state_out"])
    return conv.to_coreai()


def metadata(variant: str, mode: str) -> AIModelAssetMetadata:
    m = AIModelAssetMetadata()
    m.author = "Silero Team (snakers4/silero-vad, MIT); converted for Soroka"
    m.license = "MIT"
    io = ("main(audio[1,576]) -> prob[1,1]; mutable state `state` [2,1,128] (h;c), "
          "zero it to reset" if mode == "stateful" else
          "main(audio[1,576], state_in[2,1,128]) -> prob[1,1], state_out[2,1,128]")
    m.model_description = (
        f"Silero VAD v6 16 kHz ({variant}, {mode} state). {io}. audio = previous 64 "
        "samples (context, zeros at start) + 512 new samples, float PCM [-1,1]. "
        "prob = speech probability for the 32 ms window. See model.json."
    )
    m.creation_date = int(time.time())
    return m


def write_model_json(variants, modes) -> None:
    files = {f"{v}" + ("" if md == "stateful" else f"_{md}"):
             f"{MODEL_STEM}_{v}" + ("" if md == "stateful" else f"_{md}") + ".aimodel"
             for v in variants for md in modes}
    spec = {
        "model": "Silero VAD v6 (silero-vad pip 6.2.x, silero_vad.jit, 16 kHz branch)",
        "source": "https://github.com/snakers4/silero-vad",
        "license": "MIT",
        "files": files,
        "recommended_file": f"{MODEL_STEM}_fp32.aimodel",
        "recommended_compute_unit": "cpuOnly (SpecializationOptions.cpu_only()): ~60-66 us/window "
                                    "vs ~0.7-1.7 ms on default/GPU/ANE; fp32 is bit-exact vs "
                                    "PyTorch, fp16 on CPU max |diff| ~0.06. See RESULTS.md.",
        "dtypes": "fp32 file: all tensors float32; fp16/int8 files: all tensors float16 "
                  "(int8 = weight-only, not recommended)",
        "function": "main",
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "input_scale": "float PCM in [-1, 1] (int16 / 32768)",
        "window_samples": WINDOW,
        "window_ms": 32,
        "context_samples": CONTEXT,
        "input_samples": INPUT_LEN,
        "framing": "Non-overlapping 512-sample hops. audio[t] = concat(last 64 samples of "
                   "audio[t-1], next 512 samples). For t=0 the context is zeros. Reset context "
                   "and state together (new stream / after long gaps if desired).",
        "stateful": {
            "inputs": {"audio": {"shape": [1, INPUT_LEN]}},
            "outputs": {"prob": {"shape": [1, 1]}},
            "states": {"state": {"shape": list(STATE_SHAPE),
                                 "layout": "[0]=LSTM h, [1]=LSTM c; [2, batch=1, hidden=128]",
                                 "init": "zeros", "updated": "in place by each call"}},
        },
        "explicit": {
            "inputs": {"audio": {"shape": [1, INPUT_LEN]},
                       "state_in": {"shape": list(STATE_SHAPE)}},
            "outputs": {"prob": {"shape": [1, 1]},
                        "state_out": {"shape": list(STATE_SHAPE)}},
            "state_layout": "[0]=LSTM h, [1]=LSTM c; feed state_out back as next state_in; "
                            "init zeros",
        },
        "thresholds": {
            "speech_on": 0.5,
            "speech_off": 0.35,
            "note": "Upstream get_speech_timestamps defaults: threshold=0.5, "
                    "neg_threshold=threshold-0.15, min_speech_duration_ms=250, "
                    "min_silence_duration_ms=100, speech_pad_ms=30; "
                    "VADIterator default min_silence_duration_ms=100, speech_pad_ms=30.",
            "min_speech_duration_ms": 250,
            "min_silence_duration_ms": 100,
            "speech_pad_ms": 30,
        },
    }
    (OUT / "model.json").write_text(json.dumps(spec, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        for variant in args.variants:
            t0 = time.time()
            module, example = build(mode, variant)
            program = convert(mode, module, example, variant)
            suffix = "" if mode == "stateful" else f"_{mode}"
            path = OUT / f"{MODEL_STEM}_{variant}{suffix}.aimodel"
            program.save_asset(path, metadata(variant, mode))
            print(f"[{mode}/{variant}] saved {path.name} in {time.time() - t0:.1f}s")
    write_model_json(args.variants, args.modes)


if __name__ == "__main__":
    main()
