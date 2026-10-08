"""Cold first load (ANE compile) of a Core ML model under a fresh process name, with a watchdog.

    python3 coldload.py <model.mlmodelc> [fn1,fn2,…] [--unit ne] [--timeout 300]

Copies out/coldload to out/cold/cl_<model>_<time> (a new name = an empty Core ML cache
~/Library/Caches/<name>/com.apple.e5rt.e5bundlecache), runs it once (cold, then warm loads) and prints its JSON plus
the cache size it wrote. The cache dirs stay: remove them afterwards (`rm -rf ~/Library/Caches/cl_*`).
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
opt = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i].startswith("--")}
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
model = Path(args[0])
name = f"cl_{model.stem[:24]}_{time.strftime('%H%M%S')}"
(HERE / "out" / "cold").mkdir(parents=True, exist_ok=True)
binary = HERE / "out" / "cold" / name
shutil.copy(HERE / "out" / "coldload", binary)
cmd = [str(binary), str(model), opt.get("unit", "ne")] + args[1:2]
t0 = time.time()
try:
    p = subprocess.run(cmd, timeout=float(opt.get("timeout", 300)), capture_output=True, text=True)
except subprocess.TimeoutExpired:
    print(json.dumps({"model": model.name, "timeout_s": opt.get("timeout", 300)}))
    sys.exit(124)
cache = Path.home() / "Library" / "Caches" / name
size = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) if cache.exists() else 0
line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "{}"
res = json.loads(line) if line.startswith("{") else {"error": p.stderr[-500:]}
res |= {"wall_s": round(time.time() - t0, 1), "cache_mb": round(size / 1e6, 1), "cache_dir": str(cache)}
print(json.dumps(res))
with (HERE / "out" / "coldload.jsonl").open("a") as f:
    f.write(json.dumps(res) + "\n")
