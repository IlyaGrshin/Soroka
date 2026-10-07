"""Core ML Smart Turn parity + Python latency vs the ONNX fp32 reference and the Core AI fp16 ANE asset.

    uv run parity.py [--configs fp16io/ne fp16/ne fp16io/all fp16/cpu fp32/cpu] [--timeout 180]

Each (variant, unit) runs in its own subprocess with a hard timeout (the first load compiles for the ANE); configs run
strictly one after another. Units: cpu = cpuOnly, ne = cpuAndNeuralEngine, gpu = cpuAndGPU, all = all.
Inputs are the reference WhisperFeatureExtractor features from ../out/reference.npz (46 clips); Core AI probabilities
come from ../out/parity.json (fp16 asset on ANE / CPU, same clips).
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC_OUT = HERE.parent / "out"
OUT = HERE / "out"
UNITS = {"cpu": "CPU_ONLY", "ne": "CPU_AND_NE", "gpu": "CPU_AND_GPU", "all": "ALL"}


def worker(variant: str, unit: str) -> dict:
    import coremltools as ct

    path = OUT / f"smart_turn_v3_2_{variant}.mlmodelc"
    t0 = time.perf_counter()
    model = ct.models.CompiledMLModel(str(path), compute_units=getattr(ct.ComputeUnit, UNITS[unit]))
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ct.models.CompiledMLModel(str(path), compute_units=getattr(ct.ComputeUnit, UNITS[unit]))
    reload_s = time.perf_counter() - t0
    dtype = np.float16 if variant.endswith("io") else np.float32
    ref = np.load(SRC_OUT / "reference.npz")
    coreai = {r["unit"]: r["probs"] for r in json.loads((SRC_OUT / "parity.json").read_text())
              if r.get("variant") == "fp16"}
    names = sorted({k.split("/")[0] for k in ref.files})
    d_ref, d_ai, agree_ref, agree_ai, probs = [], [], {0.5: 0, 0.7: 0, 0.9: 0}, {0.5: 0, 0.7: 0, 0.9: 0}, {}
    for name in names:
        x = ref[f"{name}/features"][None].astype(dtype)
        p = float(np.asarray(model.predict({"input_features": x})["prob"]).reshape(-1)[0])
        r, a = float(ref[f"{name}/p_fp32"]), float(coreai["ane"][name])
        probs[name] = round(p, 4)
        d_ref.append(abs(p - r))
        d_ai.append(abs(p - a))
        for t in agree_ref:
            agree_ref[t] += (p >= t) == (r >= t)
            agree_ai[t] += (p >= t) == (a >= t)
    x = {"input_features": ref[f"{names[0]}/features"][None].astype(dtype)}
    for _ in range(10):
        model.predict(x)
    times = []
    for _ in range(200):
        t = time.perf_counter()
        model.predict(x)
        times.append((time.perf_counter() - t) * 1000)
    n = len(names)
    return {"variant": variant, "unit": unit, "load_s": round(load_s, 3), "reload_s": round(reload_s, 3),
            "clips": n, "max_dp_onnx": round(max(d_ref), 5), "mean_dp_onnx": round(float(np.mean(d_ref)), 5),
            "max_dp_coreai_ane": round(max(d_ai), 5), "mean_dp_coreai_ane": round(float(np.mean(d_ai)), 5),
            "agree_onnx": {str(k): f"{v}/{n}" for k, v in agree_ref.items()},
            "agree_coreai_ane": {str(k): f"{v}/{n}" for k, v in agree_ai.items()},
            "median_ms": round(statistics.median(times), 3), "p95_ms": round(float(np.percentile(times, 95)), 3),
            "loadavg": [round(v, 2) for v in os.getloadavg()], "probs": probs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["fp16io/ne", "fp16/ne", "fp16io/all", "fp16/cpu", "fp32/cpu"])
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--worker")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker.split("/"))))
        return
    results = []
    for config in args.configs:
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, __file__, "--worker", config], capture_output=True, text=True,
                               timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print(f"{config}: TIMEOUT after {args.timeout:.0f}s - stopping", flush=True)
            results.append({"config": config, "timeout": args.timeout})
            break
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        if lines:
            r = json.loads(lines[-1])
            results.append(r)
            print({k: v for k, v in r.items() if k != "probs"}, f"wall {time.time() - t0:.1f}s", flush=True)
        else:
            print(f"{config}: exit {p.returncode}\n" + "\n".join(p.stderr.strip().splitlines()[-8:]), flush=True)
            results.append({"config": config, "exit": p.returncode})
    (OUT / f"parity{args.tag}.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
