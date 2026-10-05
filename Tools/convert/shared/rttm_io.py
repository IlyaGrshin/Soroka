"""RTTM reading and DER accumulation (pyannote.metrics), shared by the diarization tools and Bench/scripts.

Import (sys.path insert of this directory, like nemotron_diar/parity.py → diarization/coreai_rt.py):

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))           # from Tools/convert/<x>/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/convert/shared"))  # from Bench/scripts/
    from rttm_io import read_rttm
"""

from __future__ import annotations

from pathlib import Path

# pyannote `detailed=True` component name per accumulated key
DER_KEYS = (("total", "total"), ("miss", "missed detection"), ("fa", "false alarm"), ("conf", "confusion"))


def read_rttm_segments(path) -> list[tuple[float, float, str]]:
    """SPEAKER lines as sorted (start, end, label) tuples (zero-length segments kept)."""
    segs = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER":
            s, d = float(p[3]), float(p[4])
            segs.append((s, s + d, p[7]))
    return sorted(segs)


def annotation(segs, uri):
    """pyannote Annotation of (start, end, label) segments, empty ones dropped."""
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=uri)
    for s, e, lab in segs:
        if e > s:
            ann[Segment(s, e)] = lab
    return ann


def read_rttm(path):
    """pyannote Annotation of an RTTM file in file order (uri = file stem; empty segments are dropped)."""
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=Path(path).stem)
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER" and float(p[4]) > 0:
            ann[Segment(float(p[3]), float(p[3]) + float(p[4]))] = p[7]
    return ann


class DerTotals:
    """Sums `DiarizationErrorRate(..., detailed=True)` components over files; `pct()` → DER/miss/FA/conf in %."""

    def __init__(self):
        self.tot = {k: 0.0 for k, _ in DER_KEYS}

    def add(self, detail: dict) -> None:
        for k, key in DER_KEYS:
            self.tot[k] += detail[key]

    def pct(self) -> dict[str, float]:
        t = self.tot["total"]
        miss, fa, conf = (100 * self.tot[k] / t for k in ("miss", "fa", "conf"))
        return {"DER": 100 * (self.tot["miss"] + self.tot["fa"] + self.tot["conf"]) / t,
                "miss": miss, "fa": fa, "conf": conf}
