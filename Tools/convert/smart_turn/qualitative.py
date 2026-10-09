"""P(complete) at every pause of the hesitation set, as the pipeline sees it: audio from the start of the
dictation up to 0.2 s into the pause (torch fp32 rebuild = ONNX reference within 1e-5).

    uv run --project coreml qualitative.py <repo>/Bench/manifests/turn_hesitant_ru.jsonl
"""

import json
import re
import sys
from pathlib import Path

import soundfile as sf
import torch

from common import load_filters, log_mel
from model import load_model


def main():
    manifest = Path(sys.argv[1])
    model, filters = load_model(), load_filters()
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        audio, _ = sf.read((manifest.parent / row["audio"]).resolve(), dtype="float32")
        words = re.sub(r"[|]+\d*", "|", row["ref_text"])
        out = []
        for start, _, kind in row["turn_gaps"] + [[len(audio) - 16000, None, "final"]]:
            x = torch.from_numpy(log_mel(audio[: start + 3200], filters))[None]
            with torch.no_grad():
                p = float(model(x)[0, 0])
            out.append(f"{kind}:{p:.2f}")
        print(f"{row['id']}  {' '.join(out)}  | {words}")


if __name__ == "__main__":
    main()
