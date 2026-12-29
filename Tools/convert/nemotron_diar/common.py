"""Shared paths, streaming configs and small helpers for the Nemotron 3 Diarization tools."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main_checkout() -> Path:
    """The main checkout, also when this file runs from a git worktree; outside git, the tree this file is in."""
    git = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=HERE,
                         capture_output=True, text=True, check=False)
    return Path(git.stdout.strip()).parent if git.returncode == 0 else HERE.parents[2]


# Big outputs live in the MAIN checkout (gitignored).
MAIN = main_checkout() / "Tools/convert/nemotron_diar"
OUT = MAIN / "out"
NEMO_FILE = OUT / "hf" / "Nemotron-3-Diarization.nemo"
HF_DIR = OUT / "hf"
# Diarization test sets prepared by the bench agent (read only).
BENCH = main_checkout() / "Bench"

SAMPLE_RATE = 16_000
HOP = 160          # 10 ms mel hop
SUB = 8            # feature stacking: 8 mel frames = 1 encoder frame (80 ms)
N_SPK = 8
D_MODEL = 512

# Streaming configs (all in 80 ms encoder frames), from the model card.
CONFIGS = {
    # name: (spkcache_len, fifo_len, chunk_len, right_context, update_period)
    "offline": (264, 40, 340, 40, 300),       # 30.4 s input buffer
    "low": (264, 264, 9, 4, 222),             # 1.04 s
    "very_low": (264, 264, 6, 2, 222),        # 0.64 s
    "ultra_low": (264, 264, 3, 1, 222),       # 0.32 s
}


def static_len(cfg: str) -> int:
    """Encoder frames of the static step input: cache + fifo + chunk + right context."""
    c, f, ch, rc, _ = CONFIGS[cfg]
    return c + f + ch + rc


def manifest(name: str) -> list[dict]:
    path = BENCH / "manifests" / f"diar_{name}.jsonl"
    items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for it in items:
        it["audio_path"] = (path.parent / it["audio"]).resolve()
        it["rttm_path"] = (path.parent / it["rttm"]).resolve()
    return items


def probs_to_turns(probs, threshold: float = 0.5, frame_s: float = 0.01):
    """NeMo default post-processing (onset = offset = 0.5, no padding, no min durations): [(start, end, spk)]."""
    import numpy as np

    out = []
    p = np.asarray(probs)
    for s in range(p.shape[1]):
        on = np.concatenate([[False], p[:, s] > threshold, [False]])
        d = np.diff(on.astype(np.int8))
        for b, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            out.append((b * frame_s, e * frame_s, s))
    return sorted(out)


def write_rttm(path: Path, uri: str, turns) -> None:
    path.write_text("".join(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{k} <NA> <NA>\n"
                            for s, e, k in turns))
