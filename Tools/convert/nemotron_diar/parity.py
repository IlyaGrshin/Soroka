"""Core AI parity + latency for the exported step (run each (asset, unit) in its OWN process: this script is the child).

    ../.venv/bin/python parity.py --asset out/coreai/<x>.aimodel --unit cpu|ane --probe          # latency only
    ../.venv/bin/python parity.py --asset … --unit ane --set ru --id ru_mf_1 --config low [--seconds 120]

Full mode streams the file through stream.run_stream with the Core AI step and compares the 10 ms speaker
probabilities with NeMo's (out/ref/<config>/<set>/<id>.npy; or --ref <npy>), then writes
out/coreai_runs/<asset>_<unit>/<config>/<set>/<id>.{npy,rttm,json}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from common import CONFIGS, HERE, OUT, manifest, probs_to_turns, static_len, write_rttm
from stream import log_mel, run_stream, stack_embed

sys.path.insert(0, str(HERE.parent / "diarization"))
from coreai_rt import CoreAIFunction, emit  # noqa: E402


def consts():
    d = OUT / "coreai"
    rd = lambda n, shape: np.fromfile(d / f"{n}.f32", dtype="<f4").reshape(shape)
    return rd("window", (400,)), rd("mel_filters", (128, 257)), rd("pre_encode", (512, 1024)), rd("silence", (512,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True)
    ap.add_argument("--unit", default="cpu", choices=("cpu", "ane"))
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--set")
    ap.add_argument("--id")
    ap.add_argument("--config", default="low", choices=list(CONFIGS))
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--ref")
    args = ap.parse_args()
    fn = CoreAIFunction(Path(args.asset), args.unit)
    n = fn.inputs["mask"].shape[1]
    print(f"loaded {Path(args.asset).name} on {args.unit} in {fn.load_s:.1f}s; N={n}", flush=True)
    times = []

    def step(x, mask):
        t0 = time.perf_counter()
        out = fn(embeds=x, mask=mask)["probs"]
        times.append((time.perf_counter() - t0) * 1000)
        return out

    res = {"asset": Path(args.asset).name, "unit": args.unit, "load_s": fn.load_s, "N": n}
    if args.probe:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((1, n, 512)).astype(np.float32)
        m = np.ones((1, n), np.float32)
        for _ in range(25):
            p = step(x, m)
        res |= {"probe_ok": bool(np.isfinite(p).all()), "step_ms_p50": float(np.median(times[5:])),
                "step_ms_p95": float(np.quantile(times[5:], .95))}
        print(res, flush=True)
        emit(res)
        return
    assert static_len(args.config) == n, (args.config, n)
    it = next(i for i in manifest(args.set) if i["id"] == args.id)
    audio, _ = sf.read(it["audio_path"], dtype="float32")
    if args.seconds:
        audio = audio[: int(args.seconds * 16000)]
    window, fb, w_pre, silence = consts()
    t0 = time.perf_counter()
    emb = stack_embed(log_mel(audio, window, fb), w_pre)
    probs = run_stream(emb, args.config, step, silence, n)
    wall = time.perf_counter() - t0
    audio_s = len(audio) / 16000
    run = OUT / "coreai_runs" / f"{Path(args.asset).stem}_{args.unit}" / args.config / args.set
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / f"{args.id}.npy", probs)
    turns = probs_to_turns(probs[: len(audio) // 160])
    write_rttm(run / f"{args.id}.rttm", args.id, turns)
    _, _, ch, rc, _ = CONFIGS[args.config]
    info = {"id": args.id, "audio_s": audio_s, "latency_p50_s": (ch + rc) * 0.08, "latency_p95_s": (ch + rc) * 0.08,
            "ms_per_audio_s": wall * 1000 / audio_s, "speakers": len({k for *_, k in turns}),
            "step_ms_p50": float(np.median(times[1:])), "step_ms_p95": float(np.quantile(times[1:], .95)),
            "steps": len(times)}
    ref_path = Path(args.ref) if args.ref else OUT / "ref" / args.config / args.set / f"{args.id}.npy"
    if ref_path.exists():
        ref = np.load(ref_path)
        t = min(len(ref), len(probs)) - 80
        d = np.abs(probs[:t] - ref[:t])
        info |= {"ref": str(ref_path.name), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                 "p99_abs": float(np.quantile(d, .99)), "agree": float(((probs[:t] > .5) == (ref[:t] > .5)).mean())}
    (run / f"{args.id}.json").write_text(json.dumps(info))
    print(info, flush=True)
    emit(res | info)


if __name__ == "__main__":
    main()
