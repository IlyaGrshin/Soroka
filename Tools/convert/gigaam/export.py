"""Export GigaAM-v3 e2e_ctc (encoder + CTC head) to Core AI .aimodel assets.

    uv run gigaam/export.py [--variants fp16 int8 int4 pal4 fp16_ane]

Writes to gigaam/out/:
  gigaam_v3_e2e_ctc_{fp16,int8,int4,pal4}.aimodel   `main`: features [1,64,T] -> logits
  gigaam_v3_e2e_ctc_fp16_ane.aimodel   static buckets `main_s{5,10,15,20,30}` for the ANE
  frontend.json, window.f32, mel_filters.f32   log-mel front-end spec for Swift
  vocab.json                                   CTC vocabulary
"""

import argparse
import json
import time

import torch
from coreai.runtime import AIModelAssetMetadata
from coreai_opt import ExportBackend
from coreai_opt.casting import cast_fp32_to_fp16
from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig
from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table

from common import (
    HOP_LENGTH, LOG_CLAMP_MAX, LOG_CLAMP_MIN, MODEL_STEM, N_FFT, N_MELS, OUT, REPO_ID,
    REVISION, SAMPLE_RATE, VARIANTS, WIN_LENGTH, ANE_BUCKETS_S, EncoderCTC, bucket_frames,
    frontend_arrays, load_asr,
)

# 0.5 s -> 49 mel frames; 40 s -> 3999. Rotary table covers 5000 encoder frames.
MIN_FRAMES, MAX_FRAMES = 16, 4000


def quantize(module: torch.nn.Module, variant: str, example: torch.Tensor) -> torch.nn.Module:
    """Weight-only PTQ with coreai-opt presets (no calibration data needed)."""
    if variant in ("fp16", "fp16_ane"):
        return module
    if variant == "pal4":  # 4-bit k-means LUT, one palette per 16 output channels
        pal = KMeansPalettizer(module, KMeansPalettizerConfig.presets.w4(group_size=16))
        pal.prepare(example_inputs=(example,))
        return pal.finalize(backend=ExportBackend.CoreAI).eval()
    presets = QuantizerConfig.presets
    config = {
        "int8": lambda: presets.w8(execution_mode=ExecutionMode.EAGER),  # per-channel
        "int4": lambda: presets.w4_per_block(block_size=32, execution_mode=ExecutionMode.EAGER),
    }[variant]()
    if variant == "int4":
        # Depthwise convs ([768, 1, 5]) have no input-channel axis to block over; keep them
        # (and the tiny CTC head) at int8 per-channel.
        int8 = presets.w8().global_config
        for name, mod in module.named_modules():
            if name.endswith("depthwise_conv") or name.startswith("head"):
                config.module_name_configs[name.replace(".", r"\.")] = int8
    quantizer = Quantizer(module, config)
    quantizer.prepare(example_inputs=(example,))
    return quantizer.finalize(backend=ExportBackend.CoreAI).eval()


def convert(module: torch.nn.Module, example: torch.Tensor):
    t = torch.export.Dim.DYNAMIC(min=MIN_FRAMES, max=MAX_FRAMES)
    with torch.no_grad():
        ep = torch.export.export(module, (example,), dynamic_shapes={"features": {2: t}})
    ep = ep.run_decompositions(get_decomp_table())
    ep = cast_fp32_to_fp16(ep)
    return (
        TorchConverter(mode=TorchConverter.Mode.RELEASE)
        .add_exported_program(ep, input_names=["features"], output_names=["logits"])
        .to_coreai()
    )


def metadata(variant: str) -> AIModelAssetMetadata:
    m = AIModelAssetMetadata()
    m.author = "SaluteDevices (GigaAM team); converted for Soroka"
    m.license = "MIT"
    m.model_description = (
        f"GigaAM-v3 e2e_ctc ({variant}) Conformer encoder + CTC head, Russian ASR with "
        "punctuation/normalization. Input `features`: log-mel [1, 64, T] (see frontend.json). "
        "Output `logits`: CTC log-probabilities [1, ceil(T/4), 257], blank id 256. "
        f"Source: https://huggingface.co/{REPO_ID} (revision {REVISION})"
    )
    m.creation_date = int(time.time())
    return m


def write_frontend(asr) -> None:
    window, fb = frontend_arrays(asr)
    window.astype("<f4").tofile(OUT / "window.f32")
    fb.astype("<f4").tofile(OUT / "mel_filters.f32")
    spec = {
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "input_scale": "float PCM in [-1, 1] (int16 / 32768)",
        "dither": 0.0,
        "preemphasis": None,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "center": False,
        "padding": "none; frame i covers samples [i*160, i*160+320)",
        "num_frames": "1 + (num_samples - 320) // 160 (need >= 320 samples)",
        "window": "Hann periodic (0.5-0.5*cos(2*pi*n/320)) rounded to bfloat16; use window.f32",
        "window_file": "window.f32 (float32 LE, [320])",
        "spectrum": "power = |rfft(frame * window, n=320)|^2 (161 bins, unnormalized DFT)",
        "n_mels": N_MELS,
        "mel_scale": "htk (2595*log10(1+f/700))",
        "mel_norm": None,
        "f_min": 0.0,
        "f_max": SAMPLE_RATE / 2,
        "mel_filters_file": "mel_filters.f32 (float32 LE, row-major [64, 161]); values from "
                            "the checkpoint (bfloat16-rounded torchaudio melscale_fbanks)",
        "mel": "mel[m, t] = sum_k mel_filters[m, k] * power[t, k]",
        "log": f"natural log of clamp(mel, {LOG_CLAMP_MIN}, {LOG_CLAMP_MAX})",
        "normalization": None,
        "model_input": "features float16 [1, 64, T], T in "
                       f"[{MIN_FRAMES}, {MAX_FRAMES}] (0.5 s = 49, 30 s = 2999 frames)",
        "ane_buckets": {f"main_s{s}": bucket_frames(s) for s in ANE_BUCKETS_S},
        "ane_usage": "fp16_ane asset only: zero-pad the AUDIO to the smallest bucket length "
                     "(s * 16000 samples), compute features, call main_s<s>, decode all "
                     "output frames (trailing silence is harmless; final punctuation is often "
                     "emitted after speech ends). Load with preferred compute unit = Neural "
                     "Engine.",
        "model_output": "logits float16 [1, T', 257] = CTC log-softmax; "
                        "T' = ((T-1)//2 + 1 - 1)//2 + 1 (40 ms per frame)",
    }
    (OUT / "frontend.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")


def write_vocab(asr) -> None:
    sp = asr.decoding.tokenizer.model
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    blank = asr.decoding.blank_id
    assert blank == len(pieces) == asr.head.decoder_layers[0].out_channels - 1
    vocab = {
        "type": "sentencepiece-bpe CTC",
        "vocab_size": len(pieces) + 1,
        "blank_id": blank,
        "unk_id": sp.unk_id(),
        "space_marker": "▁",
        "decoding": "argmax per frame; collapse consecutive repeats; drop blank_id; "
                    "concatenate pieces; replace '▁' with ' '; trim leading/trailing spaces. "
                    "unk_id (0, '<unk>') should be dropped/ignored.",
        "pieces": pieces,
    }
    (OUT / "vocab.json").write_text(json.dumps(vocab, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    asr, _ = load_asr()
    write_frontend(asr)
    write_vocab(asr)
    example = torch.randn(1, N_MELS, 500)

    for variant in args.variants:
        t0 = time.time()
        # Fresh weights per variant: eager CoreAI finalize frees the dense weights.
        module = quantize(EncoderCTC(load_asr()[0]).eval(), variant, example)
        program = convert(module, example)
        if variant == "fp16_ane":
            program.set_static_shape_config("main", {
                f"s{s}": {"features": (1, N_MELS, bucket_frames(s))} for s in ANE_BUCKETS_S})
        path = OUT / f"{MODEL_STEM}_{variant}.aimodel"
        program.save_asset(path, metadata(variant))
        print(f"[{variant}] saved {path.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
