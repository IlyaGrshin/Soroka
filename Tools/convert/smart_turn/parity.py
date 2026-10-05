"""Core AI parity + latency vs the ONNX fp32 reference (coreai venv).

    SMART_TURN_OUT=<big dir> ../.venv/bin/python parity.py [--configs fp16/cpu fp16/ane fp32/cpu]

Each (variant, unit) runs in its own subprocess (first load/specialization can abort the process);
one attempt per config. Units: cpu = cpu_only, ane = preferred Neural Engine (static fp16 only).
Inputs are the reference WhisperFeatureExtractor features from out/reference.npz.
"""

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time

import numpy as np

from common import FRAMES, MODEL_STEM, N_MELS, OUT


def options(unit: str):
    from coreai.runtime import ComputeUnitKind, SpecializationOptions

    if unit == "cpu":
        return SpecializationOptions.cpu_only()
    if unit == "ane":
        return SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    raise ValueError(f"{unit}: only cpu / ane (no GPU in converter processes)")


async def worker(variant: str, unit: str) -> dict:
    from coreai.runtime import AIModel, NDArray

    t0 = time.perf_counter()
    model = await AIModel.load(str(OUT / f"{MODEL_STEM}_{variant}.aimodel"), specialization_options=options(unit))
    fn = model.load_function("main")
    load_s = time.perf_counter() - t0
    d = fn.desc
    dtype = np.dtype(str(d.input_descriptor("input_features").dtype))
    assert list(d.input_descriptor("input_features").shape) == [1, N_MELS, FRAMES]
    ref = np.load(OUT / "reference.npz")
    names = sorted({k.split("/")[0] for k in ref.files})
    diffs, agree = [], {0.5: 0, 0.7: 0, 0.9: 0}
    probs = {}
    for name in names:
        x = NDArray(np.ascontiguousarray(ref[f"{name}/features"][None].astype(dtype)))
        p = float((await fn({"input_features": x}))["prob"].numpy().reshape(-1)[0])
        r = float(ref[f"{name}/p_fp32"])
        probs[name] = round(p, 4)
        diffs.append(abs(p - r))
        for t in agree:
            agree[t] += (p >= t) == (r >= t)
    x = NDArray(np.ascontiguousarray(ref[f"{names[0]}/features"][None].astype(dtype)))
    for _ in range(5):
        await fn({"input_features": x})
    times = []
    for _ in range(50):
        t = time.perf_counter()
        await fn({"input_features": x})
        times.append((time.perf_counter() - t) * 1000)
    return {"variant": variant, "unit": unit, "load_s": round(load_s, 2), "clips": len(names),
            "max_dp": round(max(diffs), 5), "mean_dp": round(float(np.mean(diffs)), 5),
            "agree": {str(k): f"{v}/{len(names)}" for k, v in agree.items()},
            "median_ms": round(statistics.median(times), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
            "probs": probs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["fp16/cpu", "fp16/ane", "fp32/cpu"])
    ap.add_argument("--worker")
    args = ap.parse_args()
    if args.worker:
        variant, unit = args.worker.split("/")
        print(json.dumps(asyncio.run(worker(variant, unit))))
        return
    results = []
    for config in args.configs:
        p = subprocess.run([sys.executable, __file__, "--worker", config], capture_output=True, text=True)
        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if lines:
            r = json.loads(lines[-1])
            results.append(r)
            print({k: v for k, v in r.items() if k != "probs"}, flush=True)
        else:
            print(f"{config}: exit {p.returncode}\n" + "\n".join(p.stderr.strip().splitlines()[-8:]), flush=True)
            results.append({"config": config, "exit": p.returncode})
    (OUT / "parity.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
