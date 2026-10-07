"""Encoder outputs for a manifest, per clip: Core ML (this probe), PyTorch fp32 or Core AI (the shipped asset).

    uv run encode.py coreml out/enc_pal6_16l_multi.mlmodelc --unit ne [--manifest …] [--limit N] [--max-seconds 5]
    uv run encode.py torch                                                  # PyTorch fp32 reference (CPU)
    ../../.venv/bin/python encode.py coreai ../out/e2e_rnnt_pal6_v2/gigaam_v3_e2e_rnnt_fp16_ane.aimodel --unit ane

-> out/enc/<tag>/<id>.npy (fp32 [T', 320], valid frames only) + out/enc/<tag>/run.json (latency per bucket, load time).
Features: the numpy GigaAM front end (common.log_mel; the Swift front end matches it). Each clip goes to the smallest
static bucket that holds it (5/10/15/20/30 s, as GigaAMRNNTEngine does), zero-padded, `length` = valid mel frames.
--max-seconds S truncates every clip to S seconds (5 s bucket probe on real speech). Run one backend per process;
the first Neural Engine load compiles, so wrap the command in watchdog.py.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

REPO = HERE.parents[3]
MANIFEST = REPO / "Bench/manifests/fleurs_ru_test_100.jsonl"
BUCKET_S = (5, 10, 15, 20, 30)


def clips(manifest: Path, limit: int | None):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    for r in rows[:limit]:
        p = Path(r["audio"])
        r["path"] = str(p if p.is_absolute() else (manifest.parent / p).resolve())
    return rows[:limit]


def bucket_for(n: int) -> int:
    for s in BUCKET_S:
        if n <= common.bucket_frames(s):
            return s
    raise ValueError(f"{n} frames > 30 s bucket")


class CoreML:
    def __init__(self, path: str, unit: str):
        import coremltools as ct
        self.ct, self.path = ct, path
        self.unit = {"cpu": ct.ComputeUnit.CPU_ONLY, "ne": ct.ComputeUnit.CPU_AND_NE,
                     "all": ct.ComputeUnit.ALL, "gpu": ct.ComputeUnit.CPU_AND_GPU}[unit]
        self.models, self.load_s, self.keep = {}, {}, []

    def fn(self, s: int):
        if s not in self.models:
            t0 = time.perf_counter()
            multi = "multi" in Path(self.path).name
            self.models[s] = self.ct.models.CompiledMLModel(
                self.path, compute_units=self.unit, function_name=f"encoder_{s}s" if multi else None)
            self.load_s[s] = round(time.perf_counter() - t0, 3)
        m = self.models[s]

        def call(x, n):
            # Keep every input alive: Core ML's E5 stream releases its input bindings lazily on a background queue
            # ("resetAfterLingering"), and coremltools' Python binding hands it numpy memory without a copy - freeing
            # the arrays between calls segfaulted the process (_PyObject_Free from -[MLFeatureValue dealloc]).
            feed = {"features": x, "length": np.array([n], np.int32)}
            self.keep.append(feed)
            return np.asarray(m.predict(feed)["encoded"]).copy()
        return call


class CoreAI:
    def __init__(self, path: str, unit: str):
        import asyncio
        from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
        self.NDArray, self.loop = NDArray, asyncio.new_event_loop()
        opts = (SpecializationOptions.cpu_only() if unit == "cpu" else
                SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
        t0 = time.perf_counter()
        self.model = self.loop.run_until_complete(AIModel.load(path, specialization_options=opts))
        self.load_s = {"asset": round(time.perf_counter() - t0, 3)}
        self.fns = {}

    def fn(self, s: int):
        if s not in self.fns:
            t0 = time.perf_counter()
            self.fns[s] = self.model.load_function(f"encoder_{s}s")
            self.load_s[s] = round(time.perf_counter() - t0, 3)
        f = self.fns[s]

        def call(x, n):
            arrs = {"features": self.NDArray(np.ascontiguousarray(x)),
                    "length": self.NDArray(np.array([n], np.int32))}
            return self.loop.run_until_complete(f(arrs))["encoded"].numpy()
        return call


class Torch:
    def __init__(self, *_):
        import torch
        from probe_buckets import LinearConv, linears_to_convs
        from rnnt_common import Encoder, load_asr
        self.torch = torch
        asr, _ = load_asr()
        self.enc = Encoder(asr).eval()
        linears_to_convs(self.enc.layers)  # same graph as the exported one (math identical to the original)
        self.enc.proj = LinearConv(self.enc.proj)
        self.load_s = {}

    def fn(self, s: int):
        def call(x, n):  # dynamic shape, unpadded: the reference the static buckets must match
            with self.torch.no_grad():
                return self.enc(self.torch.from_numpy(x[:, :, :n].astype(np.float32))).numpy()
        return call


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["coreml", "coreai", "torch"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--unit", default="ne")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--buckets", type=int, nargs="+", help="only clips whose bucket is in this list")
    ap.add_argument("--tag")
    ap.add_argument("--timing-calls", type=int, default=20)
    args = ap.parse_args()
    tag = args.tag or f"{args.backend}_{Path(args.model).stem if args.model else 'fp32'}_{args.unit}" + (
        f"_max{args.max_seconds:g}s" if args.max_seconds else "")
    out = HERE / "out" / "enc" / tag
    out.mkdir(parents=True, exist_ok=True)
    backend = {"coreml": CoreML, "coreai": CoreAI, "torch": Torch}[args.backend](args.model, args.unit)
    arrs = common.load_frontend_arrays()
    lat: dict[int, list[float]] = {}
    seen: dict[int, tuple] = {}
    t_all = time.perf_counter()
    for r in clips(args.manifest, args.limit):
        audio, sr = sf.read(r["path"], dtype="float32")
        assert sr == 16000
        if args.max_seconds:
            audio = audio[: int(args.max_seconds * sr)]
        feats = common.log_mel(audio, *arrs)
        n = feats.shape[1]
        s = bucket_for(n)
        if args.buckets and s not in args.buckets:
            continue
        x = np.zeros((1, common.N_MELS, common.bucket_frames(s)), np.float16)
        x[0, :, :n] = feats
        f = backend.fn(s)
        t0 = time.perf_counter()
        y = f(x, n)
        lat.setdefault(s, []).append((time.perf_counter() - t0) * 1000)
        seen.setdefault(s, (f, x, n))
        enc = np.asarray(y, np.float32)[0, :, : common.encoder_frames(n)].T  # [T', 320]
        np.save(out / f"{r['id']}.npy", enc)
    timing = {}
    if args.backend != "torch":  # warm latency per bucket on one real clip
        for s, (f, x, n) in sorted(seen.items()):
            for _ in range(3):
                f(x, n)
            ts = []
            for _ in range(args.timing_calls):
                t0 = time.perf_counter()
                f(x, n)
                ts.append((time.perf_counter() - t0) * 1000)
            timing[f"{s}s"] = {"median_ms": round(statistics.median(ts), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}
    run = {"backend": args.backend, "model": args.model, "unit": args.unit, "load_s": backend.load_s,
           "clips_per_bucket": {f"{s}s": len(v) for s, v in sorted(lat.items())}, "timing": timing,
           "wall_s": round(time.perf_counter() - t_all, 1), "loadavg": [round(v, 2) for v in os.getloadavg()]}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()
