"""Checks the re-authored pieces against NeMo (NeMo env, CPU):

1. numpy log-mel (stream.log_mel) vs NeMo's preprocessor;
2. the full streaming loop (stream.run_stream + nd_model.Step fp32) vs NeMo probabilities saved by nemo_ref.py.

    .venv/bin/python check_torch.py --set ru --id ru_mf_1 --config offline
Also writes the front-end constants to out/coreai/ (window.f32, mel_filters.f32, pre_encode.f32, silence.f32).
"""

from __future__ import annotations

import argparse

import numpy as np
import soundfile as sf
import torch

from common import CONFIGS, OUT, manifest, static_len
from nd_model import load_state
from stream import log_mel, run_stream, stack_embed, torch_step


def export_constants(sd) -> dict[str, np.ndarray]:
    d = OUT / "coreai"
    d.mkdir(parents=True, exist_ok=True)
    arrays = {"window": sd["preprocessor.featurizer.window"].numpy(),                 # [400]
              "mel_filters": sd["preprocessor.featurizer.fb"][0].numpy(),             # [128, 257]
              "pre_encode": sd["encoder.pre_encode.proj.weight"].numpy(),             # [512, 1024]
              "silence": sd["sortformer_modules.learnable_sil_emb"].numpy()}          # [512]
    for k, v in arrays.items():
        np.ascontiguousarray(v, dtype="<f4").tofile(d / f"{k}.f32")
    return arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="ru")
    ap.add_argument("--id", default="ru_mf_1")
    ap.add_argument("--config", default="offline", choices=list(CONFIGS))
    ap.add_argument("--seconds", type=float, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    sd = load_state(OUT / "nemo_unpacked" / "model_weights.ckpt")
    c = export_constants(sd)
    it = next(i for i in manifest(args.set) if i["id"] == args.id)
    audio, _ = sf.read(it["audio_path"], dtype="float32")
    if args.seconds:
        audio = audio[: int(args.seconds * 16000)]

    from nemo_ref import load_model
    model = load_model(args.config)
    with torch.inference_mode():
        feats, flen = model.preprocessor(input_signal=torch.from_numpy(audio)[None], length=torch.tensor([len(audio)]))
    ref_mel = feats[0, :, : int(flen)].T.numpy()
    mel = log_mel(audio, c["window"], c["mel_filters"])
    print(f"mel: ours {mel.shape} nemo {ref_mel.shape} (padded {feats.shape[-1]}), max|Δ| {np.abs(mel - ref_mel).max():.2e}"
          f" mean|Δ| {np.abs(mel - ref_mel).mean():.2e}")

    emb = stack_embed(mel, c["pre_encode"])
    n = static_len(args.config)
    probs = run_stream(emb, args.config, torch_step(n, sd), c["silence"], n)
    if args.seconds:
        with torch.inference_mode():
            _, ref = model.diarize(audio=[audio], batch_size=1, sample_rate=16000, include_tensor_outputs=True, verbose=False)
        ref = ref[0].squeeze(0).float().numpy()
    else:
        ref = np.load(OUT / "ref" / args.config / args.set / f"{args.id}.npy")
    t = min(len(ref), len(probs)) - 80  # the last chunk differs by NeMo's pad_to=16 tail
    d = np.abs(probs[:t] - ref[:t])
    agree = ((probs[:t] > 0.5) == (ref[:t] > 0.5)).mean()
    print(f"probs: ours {probs.shape} nemo {ref.shape}; max|Δ| {d.max():.4f} mean|Δ| {d.mean():.2e} p99 {np.quantile(d, .99):.4f};"
          f" binary agreement {agree * 100:.3f}%")
    np.save(OUT / "ref" / f"torch_{args.config}_{args.id}.npy", probs)


if __name__ == "__main__":
    main()
