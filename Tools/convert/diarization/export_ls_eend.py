"""Export the LS-EEND streaming step (DIHARD-III checkpoint by default) to Core AI.

    uv run export_ls_eend.py [--ckpt dih3] [--variants fp16 int8]

out/ls_eend/
  ls_eend_<ckpt>_step_{fp16,int8}.aimodel   one 100 ms step, explicit state I/O
  frontend_mel_23x129.f32, frontend_window_200.f32
  model.json                                 I/O, state, front-end, driver loop, post-processing
"""

import argparse
import json
import time

import numpy as np
import torch
from coreai.runtime import AIModelAssetMetadata
from coreai_torch import TorchConverter, get_decomp_table

from common import OUT
from export_pyannote import int8
from ls_eend_models import CKPTS, INPUT_NAMES, OUTPUT_NAMES, STATE_NAMES, LSEENDStep, load_original

LDIR = OUT / "ls_eend"
SR, WIN, HOP, NFFT, NMELS, CONTEXT, SUB = 8000, 200, 80, 256, 23, 7, 10


def example_inputs(step: LSEENDStep):
    st = step.init_state()
    return (torch.randn(1, (2 * CONTEXT + 1) * NMELS) * 0.5, *[st[n] for n in STATE_NAMES],
            torch.ones(1), torch.ones(1))


def build(ckpt: str, variant: str):
    model, cfg = load_original(ckpt)
    C = cfg["data"]["max_speakers"] + 2
    model = model.half()
    step = LSEENDStep(model, C, compute_dtype=torch.float16).eval()
    ex = example_inputs(step)
    if variant == "int8":
        step = int8(step, ex)
    return step, ex, cfg, C


def export(ckpt: str, variant: str) -> None:
    path = LDIR / f"ls_eend_{ckpt}_step_{variant}.aimodel"
    if path.exists():
        print(f"skip {path.name}")
        return
    t0 = time.time()
    step, ex, cfg, C = build(ckpt, variant)
    with torch.no_grad():
        ep = torch.export.export(step, ex)
    ep = ep.run_decompositions(get_decomp_table())
    prog = (TorchConverter(mode=TorchConverter.Mode.RELEASE)
            .add_exported_program(ep, input_names=INPUT_NAMES, output_names=OUTPUT_NAMES)
            .to_coreai())
    m = AIModelAssetMetadata()
    m.author = "Di Liang & Xiaofei Li (Westlake University, LS-EEND); converted for Soroka"
    m.license = "MIT"
    m.model_description = (
        f"LS-EEND streaming diarization step ({ckpt} checkpoint, {variant}; weights/activations "
        f"{variant}, retention state math float32). One call = one 100 ms frame. Inputs: feat f32 "
        f"[1,345] + explicit recurrent state tensors + ingest/decode flags; outputs speaker-slot "
        f"logits [1,{C}], probs [1,{C - 1}] and new_* state. See model.json. Source: "
        "https://github.com/Audio-WestlakeU/FS-EEND (LS-EEND)")
    m.creation_date = int(time.time())
    prog.save_asset(path, m)
    print(f"[{path.name}] {time.time() - t0:.0f}s")


def write_frontend_and_json(ckpt: str) -> None:
    import librosa

    mel = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NMELS).astype(np.float32)  # [23,129]
    mel.astype("<f4").tofile(LDIR / "frontend_mel_23x129.f32")
    win = librosa.filters.get_window("hann", WIN, fftbins=True).astype(np.float32)
    win.astype("<f4").tofile(LDIR / "frontend_window_200.f32")
    model, cfg = load_original(ckpt)
    C = cfg["data"]["max_speakers"] + 2
    step = LSEENDStep(model, C)
    st = step.init_state()
    spec = {
        "model": f"LS-EEND ({ckpt} checkpoint: {CKPTS[ckpt][1]}, config {CKPTS[ckpt][0]})",
        "source": "https://github.com/Audio-WestlakeU/FS-EEND (LS-EEND/), checkpoints from the "
                  "README Google-Drive links; paper arXiv:2410.06670 (IEEE TASLP 2025)",
        "license": "MIT",
        "files": {f"ls_eend_{ckpt}_step_fp16.aimodel": "fp16 weights+activations, f32 state math",
                  f"ls_eend_{ckpt}_step_int8.aimodel": "int8 per-channel weights (linear/conv), fp16 compute"},
        "function": "main",
        "frame_rate_hz": 10.0, "step_ms": 100,
        "max_speakers": cfg["data"]["max_speakers"], "num_slots": C,
        "inputs": {
            "feat": {"shape": [1, (2 * CONTEXT + 1) * NMELS], "dtype": "float32",
                     "desc": "one spliced log-mel frame (see frontend)"},
            **{n: {"shape": list(st[n].shape), "dtype": "float32", "init": "zeros"} for n in STATE_NAMES},
            "ingest": {"shape": [1], "dtype": "float32", "desc": "1.0 for real frames, 0.0 during the final flush"},
            "decode": {"shape": [1], "dtype": "float32",
                       "desc": "0.0 for the first conv_delay=9 calls (decoder warm-up, state untouched), else 1.0"},
        },
        "outputs": {
            "logits": {"shape": [1, C], "dtype": "float16", "desc": "cosine(emb, attractor) per slot; slot 0 unused"},
            "probs": {"shape": [1, C - 1], "dtype": "float16", "desc": "sigmoid(logits[:, 1:]) = speaker activity"},
            **{f"new_{n}": {"shape": list(st[n].shape), "dtype": "float32",
                            "desc": f"feed back as `{n}` on the next call"} for n in STATE_NAMES},
        },
        "state": {
            "enc_kv/enc_scale": "encoder retention (4 layers x 4 heads, dv=dk=64); scale = number of ingested frames",
            "enc_conv": "causal depthwise conv cache (kernel 16) per encoder layer",
            "cnn_buf": "last 18 encoder embeddings for the centered k=19 smoothing conv (conv_delay = 9 frames = 0.9 s)",
            "dec_kv/dec_scale": "attractor-decoder retention per layer x speaker slot x head",
            "reset": "zeros; a new recording = fresh zero state",
            "why_not_coreai_state": "explicit tensors keep the graph stateless/portable and let Swift snapshot/restore",
        },
        "driver": [
            "t = 0..T-1 (real frames): out = step(feat_t, state, ingest=1, decode = 1 if t >= 9 else 0)",
            "  -> when decode=1 the output belongs to frame t-9 (0.9 s algorithmic latency + 70 ms splice lookahead)",
            "flush (end of stream): 9 more calls with feat=0, ingest=0, decode=1 -> outputs for frames T-9..T-1",
            "state <- new_* outputs after EVERY call (the model blends dec state with `decode`)",
        ],
        "frontend": {
            "reference": "FS-EEND LS-EEND/datasets/feature.py extract_fbank(..., 'logmel23_cummn')",
            "sample_rate": SR, "resample": "mono float32 [-1,1] resampled to 8 kHz",
            "stft": {"win_length": WIN, "hop_length": HOP, "n_fft": NFFT,
                     "window": "periodic Hann(200) centered in the 256-point frame (librosa: zero-pad 28 each side); "
                               "frontend_window_200.f32",
                     "center": True, "pad_mode": "constant (zeros), n_fft//2 = 128 samples both ends "
                                                 "(librosa>=0.10 default)",
                     "frames": "1 + len//80 (minus 1 if len % 80 == 0: last frame dropped)",
                     "note": "config.yaml says n_fft 1024 but extract_fbank uses next_pow2(200)=256; FluidAudio's "
                             "metadata also lists 1024 -- the original Python code is authoritative here"},
            "spectrum": "magnitude |X|, then power |X|^2",
            "mel": "librosa.filters.mel(sr=8000, n_fft=256, n_mels=23) (Slaney, norm='slaney'); "
                   "frontend_mel_23x129.f32 float32 [23,129]",
            "log": "log10(max(mel, 1e-10))",
            "cmn": "cumulative mean normalization: y_t = x_t - mean(x_0..x_t) (causal, per recording)",
            "splice": "context 7: concat frames t-7..t+7 (zero frames outside the recording) -> 345 dims, "
                      "order [frame t-7 mels, ..., frame t+7 mels]",
            "subsample": "keep spliced frames 0, 10, 20, ... (every 10th 10-ms frame -> 100 ms)",
        },
        "postprocessing": {
            "activity": "probs > 0.5",
            "median_filter": "11 frames per speaker (scipy medfilt) in make_rttm; README: median+collar 0.25 "
                             "for CALLHOME, none for AMI/DIHARD",
            "segments": "frame k -> time k*0.1 s; contiguous active runs -> RTTM",
            "speakers": "slot index = speaker id (local to the recording); unused slots stay inactive",
        },
    }
    (LDIR / "model.json").write_text(json.dumps(spec, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="dih3", choices=list(CKPTS))
    ap.add_argument("--variants", nargs="+", default=["fp16", "int8"])
    args = ap.parse_args()
    LDIR.mkdir(parents=True, exist_ok=True)
    write_frontend_and_json(args.ckpt)
    for v in args.variants:
        export(args.ckpt, v)


if __name__ == "__main__":
    main()
