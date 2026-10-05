"""macOS TTS clip: `say` → AIFF → `afconvert` → 16 kHz mono int16 WAV. Shared by Tools/convert and Bench/scripts.

Import (sys.path insert of this directory, like nemotron_diar/parity.py → diarization/coreai_rt.py):

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))           # from Tools/convert/<x>/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/convert/shared"))  # from Bench/scripts/
    from say_tts import say_wav
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def say_wav(voice: str, text: str, wav: Path, rate: int | None = None, keep_aiff: bool = False) -> None:
    """Synthesizes `text` with `voice` (optional words-per-minute `rate`) into `wav`; the intermediate .aiff next to
    it is deleted unless `keep_aiff`."""
    aiff = Path(wav).with_suffix(".aiff")
    cmd = ["say", "-v", voice, "-o", str(aiff)] + (["-r", str(rate)] if rate else []) + [text]
    subprocess.run(cmd, check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True)
    if not keep_aiff:
        aiff.unlink()
