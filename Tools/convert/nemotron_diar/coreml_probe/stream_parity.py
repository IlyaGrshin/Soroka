"""Stream YT-RU files through the Core ML step (../stream.py numpy blueprint of the Swift NemotronDiarizer) and compare
the 10 ms speaker probabilities with the fp32 PyTorch reference of the same blueprint (torch_ref.py).

    uv run stream_parity.py out/nd_very_low_pal6.mlmodelc --unit ne --ids yt_astrology_1 … [--tag coreml_pal6_ne]
    uv run stream_parity.py ../coreml/out/nemotron_diar_very_low_pal6.mlmodelc --unit ne --ids … --tag shipped_ne
    ../.venv/bin/python torch_ref.py yt_astrology_1 …          # -> out/runs/torch_fp32/<id>.npy (NeMo env, CPU)
    uv run stream_parity.py --compare out/runs/coreml_pal6_ne out/runs/torch_fp32

(Until 0.2.5 the comparison was against the Core AI asset's runs; RESULTS.md has those numbers.)
Front-end constants come from the checkpoint (nd_model.front_end_constants). One model per process; the first Neural
Engine load compiles, so wrap the command in watchdog.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import OUT as ND_OUT, manifest  # noqa: E402
from stream import log_mel, run_stream, stack_embed  # noqa: E402


def consts():
    from nd_model import front_end_constants, load_state
    c = front_end_constants(load_state(ND_OUT / "nemo_unpacked" / "model_weights.ckpt"))
    return c["window"], c["mel_filters"], c["pre_encode"], c["silence"]


def compare(a: Path, b: Path) -> None:
    rows = []
    for f in sorted(a.glob("*.npy")):
        g = b / f.name
        if not g.exists():
            continue
        p, q = np.load(f), np.load(g)
        t = min(len(p), len(q))
        d = np.abs(p[:t] - q[:t])
        agree = float(((p[:t] > 0.5) == (q[:t] > 0.5)).mean())
        rows.append({"id": f.stem, "frames": t, "max_abs": round(float(d.max()), 4), "mean_abs": float(d.mean()),
                     "agree": round(100 * agree, 3)})
        print(json.dumps(rows[-1]))
    if rows:
        print(json.dumps({"files": len(rows), "max_abs": max(r["max_abs"] for r in rows),
                          "mean_abs": float(np.mean([r["mean_abs"] for r in rows])),
                          "min_agree": min(r["agree"] for r in rows),
                          "agree_all": round(float(np.average([r["agree"] for r in rows],
                                                              weights=[r["frames"] for r in rows])), 3)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--unit", default="ne")
    ap.add_argument("--set", default="ytru")
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--config", default="very_low")
    ap.add_argument("--tag")
    ap.add_argument("--compare", nargs=2, type=Path)
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    import coremltools as ct
    unit = {"ne": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL}[args.unit]
    t0 = time.perf_counter()
    m = ct.models.CompiledMLModel(args.model, compute_units=unit)
    load_s = time.perf_counter() - t0
    n = 536 if args.config == "very_low" else None
    keep, times = [], []

    def step(x, mask):
        feed = {"embeds": x.astype(np.float16), "mask": mask.astype(np.float16)}
        keep.append(feed)  # Core ML releases input bindings lazily (gigaam/coreml_probe/encode.py)
        if len(keep) > 64:
            del keep[:32]
        t = time.perf_counter()
        y = np.asarray(m.predict(feed)["probs"], np.float32).copy()
        times.append((time.perf_counter() - t) * 1000)
        return y

    out = HERE / "out" / "runs" / (args.tag or f"{Path(args.model).stem}_{args.unit}")
    out.mkdir(parents=True, exist_ok=True)
    window, fb, w_pre, silence = consts()
    items = [i for i in manifest(args.set) if not args.ids or i["id"] in args.ids]
    for it in items:
        audio, _ = sf.read(it["audio_path"], dtype="float32")
        t0 = time.perf_counter()
        probs = run_stream(stack_embed(log_mel(audio, window, fb), w_pre), args.config, step, silence, n)
        np.save(out / f"{it['id']}.npy", probs)
        print(json.dumps({"id": it["id"], "audio_s": round(len(audio) / 16000, 1),
                          "wall_s": round(time.perf_counter() - t0, 1)}), flush=True)
    res = {"model": args.model, "unit": args.unit, "load_s": round(load_s, 3), "steps": len(times),
           "step_ms_p50": round(statistics.median(times[5:]), 3),
           "step_ms_p95": round(float(np.quantile(times[5:], 0.95)), 3)}
    (out / "run.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
