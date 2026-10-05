#!/usr/bin/env python3
"""Size budget gate: app bundle ≤ 40 MB, release model packs ≤ 1.5 GB total, debug model cache ≤ 20 GB.

usage: uv run scripts/check_budget.py [--app path/to/Soroka.app] [--packs Bench/model_packs.json] [--debug-dir DIR]
"""
import argparse
import json
import os
import sys
from pathlib import Path

MB, GB = 1024**2, 1024**3
LIMITS = {"app": 40 * MB, "release_packs": int(1.5 * GB), "debug": 20 * GB}


def size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def human(n: int) -> str:
    return f"{n / GB:.2f} GB" if n >= GB else f"{n / MB:.1f} MB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", type=Path)
    ap.add_argument("--packs", type=Path, default=Path(__file__).parent.parent / "model_packs.json")
    ap.add_argument("--debug-dir", type=Path,
                    default=Path.home() / "Library/Application Support/Soroka-Dev/models")
    a = ap.parse_args()
    failures = []

    if a.app and a.app.exists():
        s = size(a.app)
        print(f"app bundle        {human(s):>10}  limit {human(LIMITS['app'])}")
        if s > LIMITS["app"]:
            failures.append("app")

    if a.packs.exists():
        packs = json.loads(a.packs.read_text())["packs"]
        total = 0
        for pack in packs:
            pack_size = sum(size(Path(os.path.expanduser(p))) for p in pack["files"] if Path(os.path.expanduser(p)).exists())
            missing = [p for p in pack["files"] if not Path(os.path.expanduser(p)).exists()]
            if pack.get("release", True):
                total += pack_size
            flag = f"  (missing: {len(missing)})" if missing else ""
            print(f"pack {pack['name']:<14}{human(pack_size):>10}{'' if pack.get('release', True) else '  [optional]'}{flag}")
        print(f"release packs     {human(total):>10}  limit {human(LIMITS['release_packs'])}")
        if total > LIMITS["release_packs"]:
            failures.append("release_packs")

    if a.debug_dir.exists():
        s = size(a.debug_dir)
        print(f"debug models      {human(s):>10}  limit {human(LIMITS['debug'])}")
        if s > LIMITS["debug"]:
            failures.append("debug")

    if failures:
        print(f"FAIL: {', '.join(failures)}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
