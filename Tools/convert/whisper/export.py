"""Export Whisper large-v3-turbo (HF transformers) to a Core AI .aimodel.

    uv run export.py [--model turbo|turbo_ru] [--variants fp16 int8 int4]

Based on apple/coreai-models `models/whisper/export.py` (monolithic encoder+decoder, no KV
cache, re-runs the encoder per token), restructured into three entrypoints with a
explicit (caller-owned) self-attention KV cache — see common.py for the IO contract.

Static shapes only (decoder: one token per call). Each function is saved as its own
.aimodel (a single 3-entrypoint asset crashed the Core AI runtime at load on ANE /
default specialization -- see RESULTS.md).

Writes to out/:
  <stem>_<variant>_{encoder,cross_kv,decoder}.aimodel   one function `main` each
  frontend.json, mel_filters.f32, tokenizer.json, special_tokens.json, model.json
"""

import argparse
import gc
import json
import shutil
import time

import numpy as np
import torch
from coreai.runtime import AIModelAssetMetadata
from coreai_opt import ExportBackend
from coreai_opt.casting import cast_fp32_to_fp16
from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
from coreai_torch import TorchConverter, get_decomp_table

from common import (
    HOP, MAX_TARGET, N_FFT, N_FRAMES, N_MELS, N_SAMPLES, OUT, REPOS, SAMPLE_RATE, STEMS,
    CrossKV, Decoder, Encoder, load_hf, load_processor, special_ids,
)

VARIANTS = ("fp16", "int8", "int4")
FUNCTIONS = ("encoder", "cross_kv", "decoder")


def quantize(module: torch.nn.Module, variant: str, example: tuple) -> torch.nn.Module:
    """Weight-only PTQ (no calibration data). int4 = per-block (32 along input channels)."""
    if variant == "fp16":
        return module
    presets = QuantizerConfig.presets
    if variant == "int8":
        config = presets.w8(execution_mode=ExecutionMode.EAGER)  # per-channel
    else:
        config = presets.w4_per_block(block_size=32, execution_mode=ExecutionMode.EAGER)
    q = Quantizer(module, config)
    q.prepare(example_inputs=example)
    return q.finalize(backend=ExportBackend.CoreAI).eval()


def export_program(module, example, dynamic_shapes=None):
    with torch.no_grad():
        ep = torch.export.export(module, example, dynamic_shapes=dynamic_shapes)
    ep = ep.run_decompositions(get_decomp_table())
    return cast_fp32_to_fp16(ep)


def build(hf, variant: str):
    cfg = hf.config
    L, H = cfg.decoder_layers, cfg.decoder_attention_heads
    Dh, S = cfg.d_model // H, cfg.max_source_positions
    programs = {}

    def convert(name, ep, **names):
        programs[name] = (TorchConverter(mode=TorchConverter.Mode.RELEASE)
                          .add_exported_program(ep, **names).to_coreai())

    t0 = time.time()
    ex = (torch.randn(1, N_MELS, N_FRAMES),)
    enc = quantize(Encoder(hf).eval(), variant, ex)
    convert("encoder", export_program(enc, ex), input_names=["input_features"],
            output_names=["encoder_hidden_states"])
    print(f"  encoder staged {time.time() - t0:.0f}s", flush=True)

    ex = (torch.randn(1, S, cfg.d_model),)
    ckv = quantize(CrossKV(hf).eval(), variant, ex)
    convert("cross_kv", export_program(ckv, ex), input_names=["encoder_hidden_states"],
            output_names=["cross_k", "cross_v"])

    ex = (
        torch.tensor([[50258]], dtype=torch.int32),
        torch.tensor([[0]], dtype=torch.int32),
        torch.randn(L, H, S, Dh), torch.randn(L, H, S, Dh),
        torch.zeros(L, H, MAX_TARGET, Dh), torch.zeros(L, H, MAX_TARGET, Dh),
    )
    dec = quantize(Decoder(hf, explicit_cache=True).eval(), variant, ex)
    # Explicit cache tensors instead of Core AI state: the stateful variant (state_names=
    # k_cache/v_cache, in-place write) lost earlier slots on the CPU backend.
    convert("decoder", export_program(dec, ex),
            input_names=["input_ids", "position_ids", "cross_k", "cross_v", "k_cache", "v_cache"],
            output_names=["logits", "new_k", "new_v"])
    print(f"  converted {time.time() - t0:.0f}s", flush=True)
    return programs


def metadata(key: str, variant: str, fn: str) -> AIModelAssetMetadata:
    m = AIModelAssetMetadata()
    m.author = "OpenAI (A. Radford et al.)" + (
        "; RU fine-tune by dvislobokov (Common Voice 17)" if key == "turbo_ru" else "")
    m.author += "; converted for Soroka"
    m.license = "MIT"
    m.model_description = (
        f"Whisper large-v3-turbo ({variant}) `{fn}` (function `main`); part of the "
        f"encoder / cross_kv / decoder split with an explicit self-attention KV cache. See model.json. Source: https://huggingface.co/{REPOS[key]}"
    )
    m.creation_date = int(time.time())
    return m


def write_sidecars(key: str, hf) -> None:
    proc = load_processor(key)
    fe = proc.feature_extractor
    fb = np.asarray(fe.mel_filters, dtype=np.float32).T  # [128, 201]
    assert fb.shape == (N_MELS, N_FFT // 2 + 1)
    fb.astype("<f4").tofile(OUT / "mel_filters.f32")
    spec = {
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "input_scale": "float PCM in [-1, 1] (int16 / 32768)",
        "dither": 0.0,
        "chunk": f"pad with zeros (or truncate) to exactly {N_SAMPLES} samples (30 s) BEFORE "
                 "the STFT; the model always sees a fixed 30 s window",
        "n_fft": N_FFT,
        "win_length": N_FFT,
        "hop_length": HOP,
        "window": "Hann, periodic: w[n] = 0.5 - 0.5*cos(2*pi*n/400), n=0..399",
        "center": True,
        "pad_mode": "reflect (200 samples each side, numpy 'reflect' = no edge repeat)",
        "num_frames": "1 + 480400//160 - 400//160 ... = 3001 STFT frames; DROP THE LAST -> 3000",
        "spectrum": "power = |rfft(frame * window, n=400)|^2  (201 bins, unnormalized DFT)",
        "power": 2.0,
        "n_mels": N_MELS,
        "mel_scale": "slaney (librosa default; linear below 1 kHz, log above), norm='slaney' "
                     "(area-normalized), f_min 0, f_max 8000",
        "mel_filters_file": "mel_filters.f32 (float32 LE, row-major [128, 201]) = "
                            "WhisperFeatureExtractor.mel_filters.T",
        "mel": "mel[m, t] = sum_k mel_filters[m, k] * power[t, k]",
        "log": "log_spec = log10(max(mel, 1e-10))",
        "dynamic_range": "log_spec = max(log_spec, max_over_all(log_spec) - 8.0)  "
                         "(global max over the whole [128, 3000] window incl. zero padding)",
        "normalization": "features = (log_spec + 4.0) / 4.0",
        "model_input": "input_features float16 [1, 128, 3000]",
        "reference": "HF transformers WhisperFeatureExtractor (numpy path) / openai-whisper "
                     "log_mel_spectrogram; common.log_mel() reproduces it",
    }
    (OUT / "frontend.json").write_text(json.dumps(spec, indent=2) + "\n")

    tok = proc.tokenizer
    tok.save_pretrained(OUT / "_tok")
    shutil.copy(OUT / "_tok" / "tokenizer.json", OUT / "tokenizer.json")
    shutil.rmtree(OUT / "_tok")
    ids = special_ids(tok)
    ids["vocab_size"] = hf.config.vocab_size
    ids["prompt_ru"] = [ids["sot"], ids["lang"]["ru"], ids["transcribe"], ids["notimestamps"]]
    ids["prompt_en"] = [ids["sot"], ids["lang"]["en"], ids["transcribe"], ids["notimestamps"]]
    ids["suppress_tokens"] = list(hf.generation_config.suppress_tokens or [])
    ids["begin_suppress_tokens"] = list(hf.generation_config.begin_suppress_tokens or [])
    ids["decode_text"] = ("tokenizer.json is a HF byte-level BPE (GPT-2 style); decode ids "
                          "< eot with it, skip every id >= eot (special/timestamps)")
    (OUT / "special_tokens.json").write_text(json.dumps(ids, indent=2) + "\n")

    cfg = hf.config
    L, H, D = cfg.decoder_layers, cfg.decoder_attention_heads, cfg.d_model
    Dh, S = D // H, cfg.max_source_positions
    model = {
        "architecture": "whisper-large-v3-turbo",
        "sources": REPOS,
        "files": {"pattern": "<stem>_<variant>_<function>.aimodel, each with ONE function "
                             "named `main` (function keys below = file suffix)",
                  "stems": {"whisper_large_v3_turbo": ["fp16", "int4"],
                            "whisper_large_v3_turbo_ru": ["int4"]}},
        "entrypoint": "main",
        "dims": {"n_mels": N_MELS, "n_frames": N_FRAMES, "encoder_frames": S, "d_model": D,
                 "encoder_layers": cfg.encoder_layers, "decoder_layers": L, "heads": H,
                 "head_dim": Dh, "vocab_size": cfg.vocab_size, "max_target_positions": MAX_TARGET},
        "functions": {
            "encoder": {
                "inputs": {"input_features": {"dtype": "float16", "shape": [1, N_MELS, N_FRAMES]}},
                "outputs": {"encoder_hidden_states": {"dtype": "float16", "shape": [1, S, D]}},
            },
            "cross_kv": {
                "inputs": {"encoder_hidden_states": {"dtype": "float16", "shape": [1, S, D]}},
                "outputs": {"cross_k": {"dtype": "float16", "shape": [L, H, S, Dh]},
                            "cross_v": {"dtype": "float16", "shape": [L, H, S, Dh]}},
                "note": "run once per utterance; feed outputs unchanged to every decoder call",
            },
            "decoder": {
                "inputs": {
                    "input_ids": {"dtype": "int32", "shape": [1, 1]},
                    "position_ids": {"dtype": "int32", "shape": [1, 1],
                                     "note": "absolute position of the token: 0,1,2,3 for the "
                                             "4-token prompt (4 calls), then 4, 5, ..."},
                    "cross_k": {"dtype": "float16", "shape": [L, H, S, Dh]},
                    "cross_v": {"dtype": "float16", "shape": [L, H, S, Dh]},
                    "k_cache": {"dtype": "float16", "shape": [L, H, MAX_TARGET, Dh]},
                    "v_cache": {"dtype": "float16", "shape": [L, H, MAX_TARGET, Dh]},
                },
                "cache_semantics": "explicit KV cache (NOT Core AI state; the stateful build "
                                   "was wrong on the CPU backend). Caller owns k_cache/v_cache "
                                   "(zeros per utterance), passes them as inputs; the model "
                                   "uses its own new K/V for slot p = position_ids[0,0] and "
                                   "attends to slots <= p. After each call copy new_k/new_v "
                                   "[L,H,1,Dh] into k_cache/v_cache[:, :, p, :]. Stale slots "
                                   "beyond the current position are masked, so no reset is "
                                   "needed between utterances as long as positions restart at 0.",
                "outputs": {"logits": {"dtype": "float16", "shape": [1, 1, cfg.vocab_size]},
                            "new_k": {"dtype": "float16", "shape": [L, H, 1, Dh]},
                            "new_v": {"dtype": "float16", "shape": [L, H, 1, Dh]}},
            },
        },
        "greedy_decoding": [
            "features = frontend(audio)  # see frontend.json",
            "h = encoder(features); ck, cv = cross_kv(h)",
            "prompt = special_tokens.prompt_<lang> = [sot, <|lang|>, transcribe, notimestamps]",
            "for p, tok in enumerate(prompt): logits = decoder([[tok]], [[p]], ck, cv)",
            "next = argmax(logits[0, 0])",
            "loop: decoder([next], [pos], ck, cv) until next == eot or pos == 448",
            "text = tokenizer.decode(tokens without specials)",
            "optional (HF generate parity): at first step mask begin_suppress_tokens; "
            "always mask suppress_tokens",
        ],
    }
    (OUT / "model.json").write_text(json.dumps(model, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="turbo", choices=list(REPOS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--sidecars", action="store_true", help="(re)write json/f32 sidecars")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    for variant in args.variants:
        t0 = time.time()
        hf = load_hf(args.model)  # fresh weights per variant (finalize frees dense weights)
        if args.sidecars or not (OUT / "model.json").exists():
            write_sidecars(args.model, hf)
        print(f"[{args.model}/{variant}] building...", flush=True)
        programs = build(hf, variant)
        for name, program in programs.items():
            path = OUT / f"{STEMS[args.model]}_{variant}_{name}.aimodel"
            if path.exists():
                shutil.rmtree(path) if path.is_dir() else path.unlink()
            program.save_asset(path, metadata(args.model, variant, name))
        print(f"[{args.model}/{variant}] saved in {time.time() - t0:.0f}s", flush=True)
        del programs, hf
        gc.collect()


if __name__ == "__main__":
    main()
