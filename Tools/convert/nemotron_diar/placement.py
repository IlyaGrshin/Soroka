"""Op placement (residency per compute unit) of an asset specialized for the ANE, from Core AI debug info. Own process.

    ../.venv/bin/python placement.py <asset.aimodel> [ane|cpu]
"""

import asyncio
import json
import sys
from collections import Counter

from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions

path, unit = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "ane")
opts = (SpecializationOptions.cpu_only() if unit == "cpu"
        else SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
opts = opts.with_debug(enabled=True)
model = asyncio.run(AIModel.load(path, specialization_options=opts))
info = model._debug_infos() if callable(model._debug_infos) else model._debug_infos
data = json.loads(info)
res = Counter()
for fn in data:
    for op in fn["operations"]:
        r = [m["value"]["string"]["_0"] for m in op["metadatas"] if m["key"] == "residency"]
        res["/".join(r[:2]) + ("/…" if len(r) > 2 else "")] += 1
print(len(data), "function(s); residency (per lowering level) → op count:", dict(res))
