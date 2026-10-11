#!/usr/bin/env python3
"""Size budget gate: app bundle ≤ 40 MB, release model packs ≤ 1.5 GB total, debug model cache ≤ 20 GB.

Pack files come from the pack catalog (packs.json, paths relative to the models directory; a glob in the last
component is expanded, `exclude` filters it, like soroka-pack).

usage: uv run scripts/check_budget.py [--app path/to/Soroka.app] [--packs packs.json] [--models DIR] [--debug-dir DIR]
"""
import argparse
import fnmatch
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKS_JSON = ROOT / "Packages/SorokaKit/Sources/SorokaDelivery/Resources/packs.json"

MB, GB = 1024**2, 1024**3
LIMITS = {"app": 40 * MB, "release_packs": int(1.5 * GB), "debug": 20 * GB}


def size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def pack_paths(pack: dict, models: Path) -> list[Path]:
    """The files of a packs.json entry under `models` (an unmatched glob stays as one missing path)."""
    out = []
    for pattern in pack["files"]:
        parent, _, last = pattern.rpartition("/")
        if not any(c in last for c in "*?["):
            out.append(models / pattern)
            continue
        directory = models / parent
        names = sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []
        matched = [n for n in names if fnmatch.fnmatchcase(n, last)
                   and not any(fnmatch.fnmatchcase(n, e) for e in pack.get("exclude", []))]
        out += [directory / n for n in matched] or [models / pattern]
    return out


def human(n: int) -> str:
    return f"{n / GB:.2f} GB" if n >= GB else f"{n / MB:.1f} MB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", type=Path)
    ap.add_argument("--packs", type=Path, default=PACKS_JSON, help="pack catalog (packs.json)")
    ap.add_argument("--models", type=Path, default=Path.home() / "Library/Application Support/Soroka/models")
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
            paths = pack_paths(pack, a.models)
            pack_size = sum(size(p) for p in paths if p.exists())
            missing = [p for p in paths if not p.exists()]
            total += pack_size
            flag = f"  (missing: {len(missing)})" if missing else ""
            print(f"pack {pack['id']:<14}{human(pack_size):>10}{flag}")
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
