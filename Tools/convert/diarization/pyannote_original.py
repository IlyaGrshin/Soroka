"""Run the ORIGINAL pyannote.audio 4.x community-1 pipeline (PyTorch, CPU) on the test files.

    uv run pyannote_original.py [names...]

Writes out/pyannote/rttm/<name>.original.rttm and caches intermediates (raw segmentation
log-probs, embeddings, hard clusters) in .cache/pyannote_ref/<name>.npz for the
step-by-step comparison in reference_pipeline.py.
"""

import json
import sys
import time

import numpy as np
import torch

from common import CACHE, OUT, TEST_FILES, load_wav, pyannote_snapshot, write_rttm


def main() -> None:
    from pyannote.audio import Pipeline

    names = sys.argv[1:] or TEST_FILES
    torch.set_num_threads(4)
    pipeline = Pipeline.from_pretrained(str(pyannote_snapshot()))
    timings = {}
    for name in names:
        audio = load_wav(name)
        steps = {}

        def hook(step, artefact, file=None, total=None, completed=None):
            if completed is None and artefact is not None:
                steps[step] = artefact

        t0 = time.perf_counter()
        out = pipeline({"waveform": torch.from_numpy(audio)[None], "sample_rate": 16000,
                        "uri": name}, hook=hook)
        dt = time.perf_counter() - t0
        segs = [(t.start, t.end, s) for t, _, s in out.speaker_diarization.itertracks(yield_label=True)]
        write_rttm(OUT / "pyannote" / "rttm" / f"{name}.original.rttm", name, segs)
        seg = steps["segmentation"]
        (CACHE / "pyannote_ref").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            CACHE / "pyannote_ref" / f"{name}.npz",
            segmentation=seg.data.astype(np.float32),  # multilabel (hard) after powerset conversion
            embeddings=steps["embeddings"].astype(np.float32),
            count=steps["speaker_counting"].data,
        )
        dur = len(audio) / 16000
        timings[name] = {"seconds": dt, "audio_s": dur, "rtfx": dur / dt,
                         "speakers": len(out.speaker_diarization.labels())}
        print(f"{name}: {dur:.1f}s audio in {dt:.2f}s (RTFx {dur / dt:.1f}), "
              f"{len(out.speaker_diarization.labels())} speakers")
    path = OUT / "pyannote" / "rttm" / "original_timings.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | timings, indent=1))


if __name__ == "__main__":
    main()
