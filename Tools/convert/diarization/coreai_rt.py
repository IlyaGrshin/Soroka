"""Defensive Core AI runtime helpers.

CoreAIRuntime can abort the whole process (Swift/MPSGraph assertion -> SIGTRAP/SIGABRT, no
Python traceback), e.g. when an ANE program fails to load under memory pressure. Therefore:

* every script that touches `coreai.runtime` is run by the orchestrators in a SUBPROCESS
  (`run_isolated`), and a non-zero/negative exit code is recorded instead of crashing;
* inputs are validated against the function descriptor (names, dtype, static shape),
  cast explicitly and made C-contiguous before each call;
* calls are strictly sequential (one inference in flight per process).
"""

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
UNITS = ("cpu", "gpu", "ane", "default")


def specialization(unit: str):
    from coreai.runtime import ComputeUnitKind, SpecializationOptions

    if unit == "default":
        return None
    if unit == "cpu":
        return SpecializationOptions.cpu_only()
    kind = {"gpu": ComputeUnitKind.gpu(), "ane": ComputeUnitKind.neural_engine()}[unit]
    return SpecializationOptions.from_preferred_compute_unit_kind(kind)


class CoreAIFunction:
    """Synchronous wrapper around one InferenceFunction with strict input validation."""

    def __init__(self, path: Path, unit: str = "cpu", function: str = "main"):
        from coreai.runtime import AIModel

        self.loop = asyncio.new_event_loop()
        opts = specialization(unit)
        t0 = time.perf_counter()
        if opts is None:
            model = self.loop.run_until_complete(AIModel.load(str(path)))
        else:
            model = self.loop.run_until_complete(AIModel.load(str(path), specialization_options=opts))
        self.fn = model.load_function(function)
        self.load_s = time.perf_counter() - t0
        d = self.fn.desc
        self.inputs = {n: d.input_descriptor(n) for n in d.input_names}
        self.output_names = list(d.output_names)
        self.path, self.unit = Path(path), unit

    def _prepare(self, name: str, arr: np.ndarray):
        from coreai.runtime import NDArray

        if name not in self.inputs:
            raise KeyError(f"{self.path.name}: unexpected input {name!r}; expects {list(self.inputs)}")
        desc = self.inputs[name]
        dtype = np.dtype(str(desc.dtype))
        arr = np.asarray(arr)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{self.path.name}: input {name!r} contains NaN/Inf")
        shape = list(desc.shape)
        if len(shape) != arr.ndim or any(s > 0 and s != a for s, a in zip(shape, arr.shape)):
            raise ValueError(f"{self.path.name}: input {name!r} shape {arr.shape} != {shape}")
        return NDArray(np.ascontiguousarray(arr.astype(dtype, copy=False)))

    def __call__(self, **inputs) -> dict:
        missing = set(self.inputs) - set(inputs)
        if missing:
            raise KeyError(f"{self.path.name}: missing inputs {sorted(missing)}")
        feed = {n: self._prepare(n, a) for n, a in inputs.items()}
        out = self.loop.run_until_complete(self.fn(feed))
        return {n: out[n].numpy().astype(np.float32) for n in self.output_names}


def run_isolated(args: list[str], timeout: float = 3600, log: Path | None = None) -> dict:
    """Run `python <args>` in a subprocess; the child prints one JSON line prefixed with
    '@@RESULT ' on success. Returns {"ok": bool, "returncode": int, "result": ..., "tail": str}."""
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -999, e.stdout or "", (e.stderr or "") + "\nTIMEOUT"
        out = out.decode() if isinstance(out, bytes) else out
        err = err.decode() if isinstance(err, bytes) else err
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(out + "\n----- stderr -----\n" + err)
    result = None
    for line in out.splitlines():
        if line.startswith("@@RESULT "):
            result = json.loads(line[len("@@RESULT "):])
    tail = "\n".join((out + err).strip().splitlines()[-6:])
    return {"ok": rc == 0 and result is not None, "returncode": rc, "result": result,
            "tail": tail, "wall_s": time.perf_counter() - t0}


def emit(result) -> None:
    print("@@RESULT " + json.dumps(result), flush=True)
