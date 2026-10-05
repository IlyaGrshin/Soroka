"""NeMo reference run of Nemotron 3 Diarization (CPU, fp32) on a bench manifest.

    .venv/bin/python nemo_ref.py --set ami|ru|ytru --config offline|low|very_low|ultra_low [--only ID ...]

Writes out/ref/<config>/<set>/<id>.{npy,rttm,json}: 10 ms speaker probabilities [T, 8], RTTM with NeMo's default
post-processing (threshold 0.5) and a JSON compatible with Bench/scripts/score_live_diar.py.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import soundfile as sf
import torch

from common import CONFIGS, NEMO_FILE, OUT, SAMPLE_RATE, manifest, probs_to_turns, write_rttm


def load_model(config: str):
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.restore_from(restore_path=str(NEMO_FILE), map_location="cpu", strict=False)
    model.eval()
    c, f, ch, rc, up = CONFIGS[config]
    m = model.sortformer_modules
    m.spkcache_len, m.fifo_len, m.chunk_len, m.chunk_right_context, m.spkcache_update_period = c, f, ch, rc, up
    model._check_streaming_parameters()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.config)
    out = OUT / "ref" / args.config / args.set
    out.mkdir(parents=True, exist_ok=True)
    _, _, ch, rc, _ = CONFIGS[args.config]
    for it in manifest(args.set):
        if args.only and it["id"] not in args.only:
            continue
        if (out / f"{it['id']}.json").exists():
            print(f"skip {it['id']} (done)")
            continue
        audio, sr = sf.read(it["audio_path"], dtype="float32", always_2d=True)
        assert sr == SAMPLE_RATE, (it["id"], sr)
        audio = audio.mean(axis=1)
        t0 = time.perf_counter()
        with torch.inference_mode():
            _, probs = model.diarize(audio=[audio], batch_size=1, sample_rate=SAMPLE_RATE,
                                     include_tensor_outputs=True, verbose=False)
        dt = time.perf_counter() - t0
        p = probs[0].squeeze(0).float().numpy()
        np.save(out / f"{it['id']}.npy", p.astype(np.float32))
        turns = probs_to_turns(p)
        write_rttm(out / f"{it['id']}.rttm", it["id"], turns)
        audio_s = len(audio) / SAMPLE_RATE
        info = {"id": it["id"], "audio_s": audio_s, "latency_p50_s": (ch + rc) * 0.08, "latency_p95_s": (ch + rc) * 0.08,
                "ms_per_audio_s": dt * 1000 / audio_s, "speakers": len({k for _, _, k in turns}),
                "engine": "nemo-cpu-fp32", "config": args.config, "frames": int(p.shape[0])}
        (out / f"{it['id']}.json").write_text(json.dumps(info))
        print(f"{it['id']}: {audio_s:.0f} s audio in {dt:.1f} s (RTFx {audio_s / dt:.1f}), {info['speakers']} speakers",
              flush=True)


if __name__ == "__main__":
    main()
