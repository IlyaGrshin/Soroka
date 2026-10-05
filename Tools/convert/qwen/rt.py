"""Core AI runtime helpers: function wrapper with input validation + explicit-cache session.

Always used from a worker subprocess (a runtime crash must not take the driver down).
"""

import asyncio
import sys
import time

import numpy as np

DT = {"float16": np.float16, "float32": np.float32, "int32": np.int32}


def log(msg):
    print(f"[worker] {msg}", file=sys.stderr, flush=True)


def spec_options(units):
    from coreai.runtime import ComputeUnitKind, SpecializationOptions
    if units == "cpu":
        return SpecializationOptions.cpu_only()
    if units == "gpu":
        return SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    raise ValueError(units)


class Fn:
    def __init__(self, model, name):
        self.f = model.load_function(name)
        self.name = name
        d = self.f.desc
        self.inputs = {n: self._spec(d.input_descriptor(n)) for n in d.input_names}
        self.outputs = list(d.output_names)

    @staticmethod
    def _spec(desc):
        s = str(desc)
        shape = [int(v) for v in s[s.index("[") + 1: s.index("]")].split(",") if v.strip()]
        dtype = s.split("]")[1].split(",")[1].strip()
        return shape, dtype

    def prepare(self, name, arr):
        from coreai.runtime import NDArray
        arr = np.ascontiguousarray(arr)
        shape, dtype = self.inputs[name]
        if arr.dtype != DT[dtype]:
            raise TypeError(f"{self.name}.{name}: dtype {arr.dtype} != {dtype}")
        if list(arr.shape) != shape:
            raise ValueError(f"{self.name}.{name}: shape {arr.shape} vs {shape}")
        return NDArray(arr)

    async def __call__(self, inputs):
        from coreai.runtime import NDArray
        if set(inputs) != set(self.inputs):
            raise KeyError(f"{self.name}: inputs {sorted(inputs)} vs {sorted(self.inputs)}")
        ins = {k: v if isinstance(v, NDArray) else self.prepare(k, v) for k, v in inputs.items()}
        return await self.f(ins, state={})


class Model:
    """All functions of the asset + caller-owned explicit caches (numpy)."""

    def __init__(self, fns, shapes):
        self.fns = fns
        self.shapes = shapes
        self.call_s = 0.0          # time inside Core AI calls
        self.calls = 0
        self.reset()

    @classmethod
    async def load(cls, path, units, names):
        from coreai.runtime import AIModel
        t0 = time.perf_counter()
        model = await AIModel.load(str(path), specialization_options=spec_options(units))
        fns = {n: Fn(model, n) for n in names}
        f = fns[names[0]]
        shapes = {k: tuple(f.inputs[k][0]) for k in ("k_cache", "v_cache", "conv_state", "rec_state")}
        m = cls(fns, shapes)
        m.load_s = time.perf_counter() - t0
        return m

    def reset(self):
        self.np = {k: np.zeros(s, np.float16) for k, s in self.shapes.items()}
        self.nd = {}
        self.pos = 0

    def snapshot(self):
        return {k: v.copy() for k, v in self.np.items()}, self.pos

    def restore(self, snap):
        self.np = {k: v.copy() for k, v in snap[0].items()}
        self.nd = {}
        self.pos = snap[1]

    async def step(self, fn_name, tokens, commit=None):
        """Run `tokens` (len <= N) at self.pos. Writes the first `commit` (default all) new K/V
        rows and takes the returned conv/rec states (commit must be 0 or all); advances pos. Returns logits [n, V]."""
        f = self.fns[fn_name]
        N = f.inputs["input_ids"][0][1]
        n = len(tokens)
        assert 0 < n <= N
        ids = np.zeros((1, N), np.int32)
        ids[0, :n] = tokens
        pos = np.full((1, N), -1, np.int32)
        pos[0, :n] = np.arange(self.pos, self.pos + n)
        if n < N and not fn_name.startswith("prefill"):
            raise ValueError("only prefill functions accept padding")
        ins = {"input_ids": ids, "position_ids": pos}
        for k in self.shapes:
            if k not in self.nd:
                self.nd[k] = f.prepare(k, self.np[k])
            ins[k] = self.nd[k]
        t0 = time.perf_counter()
        out = await f(ins)
        self.call_s += time.perf_counter() - t0
        self.calls += 1
        c = n if commit is None else commit
        if c not in (0, n):
            raise ValueError("partial commit would keep the GDN state of all n tokens; "
                             "restore a snapshot and re-run the accepted prefix instead")
        if c:
            p = self.pos
            self.np["k_cache"][:, :, p:p + c] = out["new_k"].numpy()[:, :, :c]
            self.np["v_cache"][:, :, p:p + c] = out["new_v"].numpy()[:, :, :c]
            self.np["conv_state"] = out["new_conv_state"].numpy()
            self.np["rec_state"] = out["new_rec_state"].numpy()
            self.nd = {}
            self.pos += c
        lg = out["logits"].numpy()[0]
        return lg

    async def prefill(self, tokens, buckets=(64, 256, 1024)):
        """Prompt of any length: largest buckets first, last piece in the smallest fitting bucket."""
        i = 0
        lg = None
        while i < len(tokens):
            rest = len(tokens) - i
            b = next((b for b in buckets if b >= rest), buckets[-1])
            piece = tokens[i:i + b]
            lg = await self.step(f"prefill_{b}", piece)
            i += len(piece)
        return lg[-1]


def run(coro):
    return asyncio.run(coro)
