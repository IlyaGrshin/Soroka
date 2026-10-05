"""Shared paths/helpers for the diarization converters."""

import os
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUT = ROOT / "out"
AUDIO = CACHE / "audio"
TESTDATA = OUT / "testdata"
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

# Ungated mirror with byte-identical files (LFS sha256 verified against the gated
# pyannote/speaker-diarization-community-1, see RESULTS.md).
PYANNOTE_REPO = "pyannote-community/speaker-diarization-community-1"
PYANNOTE_GATED_REPO = "pyannote/speaker-diarization-community-1"

TEST_FILES = ["tts_2spk", "tts_4spk", "ami_es2004a"]


def pyannote_snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(PYANNOTE_REPO, allow_patterns=["*.yaml", "*.bin", "*.npz", "*.md"]))


def load_wav(name: str, sr: int = 16000) -> np.ndarray:
    x, file_sr = sf.read(AUDIO / f"{name}.wav", dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        import librosa

        x = librosa.resample(x, orig_sr=file_sr, target_sr=sr)
    return x.astype(np.float32)


def write_rttm(path: Path, uri: str, segments) -> None:
    """segments: iterable of (start, end, label)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s, e, lab in sorted(segments):
            if e - s <= 0:
                continue
            f.write(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {lab} <NA> <NA>\n")


def read_rttm(path: Path):
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=Path(path).stem)
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p or p[0] != "SPEAKER":
            continue
        s, d = float(p[3]), float(p[4])
        ann[Segment(s, s + d)] = p[7]
    return ann


def der(ref_path: Path, hyp_path: Path, collar: float = 0.0) -> dict:
    from pyannote.metrics.diarization import DiarizationErrorRate

    ref, hyp = read_rttm(ref_path), read_rttm(hyp_path)
    m = DiarizationErrorRate(collar=collar, skip_overlap=False)
    d = m(ref, hyp, detailed=True)
    total = d["total"]
    return {
        "DER": d["diarization error rate"],
        "miss": d["missed detection"] / total,
        "fa": d["false alarm"] / total,
        "conf": d["confusion"] / total,
        "n_ref": len(ref.labels()),
        "n_hyp": len(hyp.labels()),
    }
