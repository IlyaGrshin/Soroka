"""Core-call-only timing (no host cache copies): the same pre-wrapped NDArray inputs are reused for
every call, like a Swift caller with preallocated buffers. usage: time_calls.py cpu|gpu"""
import asyncio, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import OUT, STEM
from rt import Model

async def main(units):
    m = await Model.load(OUT / f"{STEM}_int8.aimodel", units, ["decode", "verify", "prefill_256"])
    print("load_s", round(m.load_s, 1))
    for fn, n in (("decode", 1), ("verify", 8), ("prefill_256", 256)):
        f = m.fns[fn]
        ins = {"input_ids": np.full((1, n), 500, np.int32), "position_ids": (np.arange(n, dtype=np.int32) + 300)[None]}
        ins.update({k: f.prepare(k, v) for k, v in m.np.items()})
        ins = {k: (f.prepare(k, v) if isinstance(v, np.ndarray) else v) for k, v in ins.items()}
        ts = []
        for _ in range(12 if n < 256 else 5):
            t0 = time.perf_counter(); await f(ins); ts.append(time.perf_counter() - t0)
        med = statistics.median(ts[1:])
        print(f"{fn}: {1000 * med:.1f} ms/call -> {n / med:.1f} tok/s")
asyncio.run(main(sys.argv[1]))
