"""Export GigaAM-v3 e2e_rnnt (Conformer encoder + RNN-T decoder/joint) to Core AI.

    uv run gigaam/export_rnnt.py [--variants fp16 int8] [--meta-only]

Writes gigaam/out/e2e_rnnt/:
  gigaam_v3_e2e_rnnt_{fp16,int8}.aimodel   functions:
      encoder                     dynamic T, features [1,64,T] -> encoded [1,320,T']   (CPU)
      encoder_5s ... encoder_30s  static, features [1,64,Tb] zero-padded + length -> encoded (ANE)
      decoder                     one LSTM step (CPU)
      joint                       encoder frame + decoder out -> token logits (CPU)
  frontend.json, window.f32, mel_filters.f32   (identical to the e2e_ctc front-end)
  vocab.json, model.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import torch
from torch import nn

import common
from rnnt_common import (
    asset_name, BUCKETS, MAX_FRAMES, MAX_SYMBOLS, MIN_FRAMES, N_MELS, OUT, REVISION, STEM, VARIANTS, Decoder,
    Encoder, Joint, build_vocab, encoder_frames, load_asr,
)

D_JOINT, D_PRED, N_CLASSES, BLANK = 320, 320, 1025, 1024


class DynEncoder(nn.Module):
    def __init__(self, enc: Encoder):
        super().__init__()
        self.enc = enc

    def forward(self, features):
        return self.enc(features)


class StaticEncoder(nn.Module):
    def __init__(self, enc: Encoder):
        super().__init__()
        self.enc = enc

    def forward(self, features, length):
        return self.enc(features, length)


def examples(name: str):
    h = torch.zeros(1, 1, D_PRED)
    if name == "encoder":
        return (torch.randn(1, N_MELS, 500),)
    if name == "decoder":
        return (torch.tensor([[BLANK]], dtype=torch.int32), h, h.clone())
    if name == "joint":
        return (torch.randn(1, D_JOINT), torch.randn(1, D_JOINT))
    t = BUCKETS[name]
    return (torch.randn(1, N_MELS, t), torch.tensor([t - 37], dtype=torch.int32))


def io_names(name: str):
    return {"encoder": (["features"], ["encoded"]),
            "decoder": (["token", "h", "c"], ["decoder_out", "h_out", "c_out"]),
            "joint": (["encoder_frame", "decoder_out"], ["token_logits"])}.get(
        name, (["features", "length"], ["encoded"]))


def quantize(module: nn.Module, variant: str, example: tuple) -> nn.Module:
    """Weight-only int8 per-output-channel PTQ (no calibration data)."""
    if variant == "fp16":
        return module
    from coreai_opt import ExportBackend
    from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
    q = Quantizer(module, QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER))
    q.prepare(example_inputs=example)
    return q.finalize(backend=ExportBackend.CoreAI).eval()


def export_program(module, args, dynamic_shapes):
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import get_decomp_table
    with torch.no_grad():
        ep = torch.export.export(module.eval(), args, dynamic_shapes=dynamic_shapes)
    ep = ep.run_decompositions(get_decomp_table())
    return cast_fp32_to_fp16(ep)


def build_asset(variant: str, functions: list[str]):
    from coreai_torch import TorchConverter
    asr, _ = load_asr()
    enc = Encoder(asr).eval()
    if variant != "fp16":
        enc = quantize(DynEncoder(enc), variant, examples("encoder")).enc
    mods = {"encoder": DynEncoder(enc),
            "decoder": quantize(Decoder(asr).eval(), variant, examples("decoder")),
            "joint": quantize(Joint(asr).eval(), variant, examples("joint"))}
    mods |= {n: StaticEncoder(enc) for n in BUCKETS}
    del asr
    gc.collect()
    t = torch.export.Dim.DYNAMIC(min=MIN_FRAMES, max=MAX_FRAMES)
    dyn = {"encoder": {"features": {2: t}}}
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    for fn in functions:
        t0 = time.time()
        ep = export_program(mods[fn], examples(fn), dyn.get(fn))
        ins, outs = io_names(fn)
        conv.add_exported_program(ep, input_names=ins, output_names=outs, entrypoint_name=fn)
        print(f"  [{variant}] exported {fn} in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    program = conv.to_coreai()
    print(f"  [{variant}] to_coreai in {time.time() - t0:.0f}s", flush=True)
    return program


def metadata(variant: str):
    from coreai.runtime import AIModelAssetMetadata
    m = AIModelAssetMetadata()
    m.author = "SaluteDevices (GigaAM team); converted for Soroka"
    m.license = "MIT"
    fns = "decoder, joint (one RNN-T step; CPU)" if variant == "step_fp16" else \
        ("encoder_5s/10s/15s/20s/30s only (static, pad-masked; load with preferred Neural Engine); "
           "decoder/joint are in the fp16 asset") if variant == "fp16_ane" else \
        "encoder (dynamic), encoder_5s/10s/15s/20s/30s (static, pad-masked), decoder, joint"
    m.model_description = (
        f"GigaAM-v3 e2e_rnnt ({variant}): Conformer encoder + RNN-T (LSTM) transducer, Russian ASR "
        f"with punctuation/normalization. Functions: {fns}. See model.json / frontend.json. "
        f"Source: https://huggingface.co/{common.REPO_ID} (revision {REVISION})")
    m.creation_date = int(time.time())
    return m


def write_meta(asr) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    window, fb = common.frontend_arrays(asr)
    w0, fb0 = common.load_frontend_arrays()
    assert (window == w0).all() and (fb == fb0).all(), "front-end differs from e2e_ctc"
    window.astype("<f4").tofile(OUT / "window.f32")
    fb.astype("<f4").tofile(OUT / "mel_filters.f32")
    fe = json.loads((common.OUT / "frontend.json").read_text())
    fe["model_input"] = (f"`encoder`: features float16 [1, 64, T], T in [{MIN_FRAMES}, {MAX_FRAMES}]. "
                         "`encoder_<N>s`: features float16 [1, 64, Tb] = the T valid frames followed by "
                         "zeros (any pad value works, it is masked) + length int32 [1] = T")
    fe["ane_buckets"] = dict(BUCKETS)
    fe["ane_usage"] = ("compute features of the real audio only (T frames), pick the smallest bucket "
                       "with Tb >= T, copy them into a zero [1,64,Tb] buffer, pass length=[T], use the "
                       "first T'(T) encoded frames. Pad-masked: equals `encoder` on the unpadded input.")
    fe["model_output"] = ("encoded float16 [1, 320, T'] (already multiplied by the joint's encoder "
                          "linear); T' = ((T-1)//2 + 1 - 1)//2 + 1 (40 ms per frame)")
    (OUT / "frontend.json").write_text(json.dumps(fe, indent=2, ensure_ascii=False) + "\n")
    (OUT / "vocab.json").write_text(json.dumps(build_vocab(asr), indent=0, ensure_ascii=False) + "\n")

    f16 = "float16"
    fns = {
        "encoder": {
            "inputs": {"features": {"dtype": f16, "shape": [1, N_MELS, "T"], "T_range": [MIN_FRAMES, MAX_FRAMES]}},
            "outputs": {"encoded": {"dtype": f16, "shape": [1, D_JOINT, "T_enc"],
                                    "note": "already projected by the joint's encoder linear (head.joint.enc); "
                                            "T_enc = 2x (t-1)//2+1 (= ceil(T/4))"}},
            "note": "dynamic shape, full-context Conformer; run on CPU",
        },
        "decoder": {
            "inputs": {"token": {"dtype": "int32", "shape": [1, 1],
                                 "note": f"previous emitted token; blank_id={BLANK} as start-of-sequence"},
                       "h": {"dtype": f16, "shape": [1, 1, D_PRED]},
                       "c": {"dtype": f16, "shape": [1, 1, D_PRED]}},
            "outputs": {"decoder_out": {"dtype": f16, "shape": [1, D_JOINT],
                                        "note": "already projected by the joint's prediction linear (head.joint.pred)"},
                        "h_out": {"dtype": f16, "shape": [1, 1, D_PRED]},
                        "c_out": {"dtype": f16, "shape": [1, 1, D_PRED]}},
            "note": "one LSTM (1 layer, 320) prediction-network step; state explicit, zeros at start; "
                    "embedding(blank) is the zero vector = GigaAM's start input. Run on CPU",
        },
        "joint": {
            "inputs": {"encoder_frame": {"dtype": f16, "shape": [1, D_JOINT], "note": "encoded[0, :, t]"},
                       "decoder_out": {"dtype": f16, "shape": [1, D_JOINT]}},
            "outputs": {"token_logits": {"dtype": f16, "shape": [1, N_CLASSES],
                                         "note": f"1024 pieces + blank (blank_id={BLANK}); unnormalized "
                                                 "(apply log_softmax if scores are needed)"}},
            "note": "relu(encoder_frame + decoder_out) -> linear 320->1025. Run on CPU",
        },
    }
    for name, tb in BUCKETS.items():
        fns[name] = {
            "inputs": {"features": {"dtype": f16, "shape": [1, N_MELS, tb],
                                    "note": "valid frames first, then padding (zeros); padding is masked"},
                       "length": {"dtype": "int32", "shape": [1], "note": "number of valid mel frames T <= Tb"}},
            "outputs": {"encoded": {"dtype": f16, "shape": [1, D_JOINT, encoder_frames(tb)],
                                    "note": "use the first T_enc(length) frames only"}},
            "note": f"static-shape bucket (<= {name.split('_')[1]}) for the Neural Engine; same math as "
                    "`encoder` on the unpadded input (pad-masked subsampling, attention keys, conv)",
        }
    model = {
        "name": "gigaam_v3_e2e_rnnt",
        "source": f"https://huggingface.co/{common.REPO_ID} (revision {REVISION})",
        "license": "MIT",
        "assets": {v: asset_name(v) for v in VARIANTS},
        "asset_usage": {
            "fp16": "all functions; load with cpu_only() for encoder (dynamic or static buckets), decoder "
                    "and joint. Do NOT load it with preferred Neural Engine: the buckets do not go to "
                    "the ANE inside this multi-function asset (falls back, GPU-like latency/numerics)",
            "int8": "same functions as fp16, int8 weights (w8 per-channel); CPU only",
            "fp16_ane": "encoder_5s ... encoder_30s only; load with preferred Neural Engine (first "
                        "load compiles ~90 s, cached afterwards). Pair with decoder/joint from the "
                        "step_fp16 asset (or the fp16 asset) on CPU",
            "step_fp16": "decoder + joint only (fp16, same I/O names/shapes as in the fp16 asset); load "
                         "with cpu_only(). Recommended app pairing: fp16_ane (encoder, ANE) + step_fp16 "
                         "(decoder/joint, CPU); the full fp16 asset is then only a CPU encoder fallback",
        },
        "architecture": {
            "encoder": "Conformer (rotary MHSA, conv1d striding x4 subsampling, layer-norm conv module)",
            "d_model": 768, "layers": 16, "heads": 16, "subsampling_factor": 4,
            "encoder_frame_seconds": 0.04,
            "transducer": "RNN-T",
            "vocab_size": 1024, "blank_id": BLANK, "durations": None,
            "pred_layers": 1, "pred_hidden": D_PRED, "joint_hidden": D_JOINT,
            "output": "punctuated, normalized Russian text (digits, %, °C, ₽ ...)",
        },
        "functions": fns,
        "states": "none (LSTM state is explicit decoder input/output)",
        "decoding": {
            "name": "rnnt_greedy",
            "steps": [
                "h=c=0 [1,1,320]; (dec, h, c) = decoder(token=blank_id, h, c)",
                "for t in 0..<T_enc: symbols = 0",
                "  while symbols < max_symbols_per_step: k = argmax(joint(encoded[0, :, t], dec).token_logits)",
                "    if k == blank_id: break",
                "    emit k; (dec, h, c) = decoder(k, h, c); symbols += 1",
                "(dec, h, c) are only updated after a non-blank emission; on blank keep them and move to t+1",
            ],
            "max_symbols_per_step": MAX_SYMBOLS,
            "reference": "modeling_gigaam.RNNTGreedyDecoding._greedy_decode",
        },
        "long_audio": "positional table covers 5000 encoder frames; the model card recommends <= 25 s "
                      "per segment, the largest static bucket is 30 s; segment longer audio (VAD)",
    }
    (OUT / "model.json").write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--meta-only", action="store_true")
    args = ap.parse_args()
    asr, _ = load_asr()
    write_meta(asr)
    del asr
    if args.meta_only:
        return
    for variant in args.variants:
        t0 = time.time()
        # The Neural Engine only takes the static buckets when they are alone in the asset: with the
        # multi-function asset, preferred-ANE fell back (see RESULTS_rnnt.md). Hence fp16_ane.
        functions = (list(BUCKETS) if variant == "fp16_ane" else ["decoder", "joint"] if variant == "step_fp16"
                     else ["encoder", *BUCKETS, "decoder", "joint"])
        program = build_asset("fp16" if variant in ("fp16_ane", "step_fp16") else variant, functions)
        path = OUT / asset_name(variant)
        if path.exists():  # never delete: write next to it and let the user swap
            path = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}.aimodel")
        program.save_asset(path, metadata(variant))
        del program
        gc.collect()
        print(f"[{variant}] saved {path.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
