"""Shared paths, streaming configs and small helpers for the Nemotron 3 Diarization tools."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Big outputs live in the MAIN checkout (gitignored), also when this file runs from a worktree.
MAIN = Path("/Users/grshn/Documents/GitHub/Soroka/Tools/convert/nemotron_diar")
OUT = MAIN / "out"
NEMO_FILE = OUT / "hf" / "Nemotron-3-Diarization.nemo"
HF_DIR = OUT / "hf"
# Diarization test sets prepared by the bench agent (read only).
BENCH = Path("/Users/grshn/Documents/GitHub/Soroka/.claude/worktrees/agent-a25cc8632362222e2/Bench")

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


def latency_s(cfg: str) -> float:
    """Algorithmic latency of a config: chunk + right context (80 ms encoder frames)."""
    _, _, ch, rc, _ = CONFIGS[cfg]
    return (ch + rc) * 0.08


def compare_probs(p, q, tail: int = 80):
    """|p - q| and binary (> 0.5) agreement over the common prefix of two [T, 8] probability arrays,
    minus the last `tail` frames (the last chunk differs by NeMo's pad_to=16 tail)."""
    import numpy as np

    t = min(len(p), len(q)) - tail
    return np.abs(p[:t] - q[:t]), ((p[:t] > 0.5) == (q[:t] > 0.5)).mean()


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
