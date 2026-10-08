"""fp32 PyTorch reference of the same streaming blueprint (../stream.py + nd_model.Step), for the parity table.

    ../.venv/bin/python torch_ref.py yt_astrology_1 …      # -> out/runs/torch_fp32/<id>.npy (CPU, ~1-3 min per 5 min file)
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import OUT, manifest, static_len  # noqa: E402
from nd_model import load_state  # noqa: E402
from stream import log_mel, run_stream, stack_embed, torch_step  # noqa: E402
from stream_parity import consts  # noqa: E402

out = HERE / "out" / "runs" / "torch_fp32"
out.mkdir(parents=True, exist_ok=True)
n = static_len("very_low")
step = torch_step(n, load_state(OUT / "nemo_unpacked" / "model_weights.ckpt"))
window, fb, w_pre, silence = consts()
for it in manifest("ytru"):
    if it["id"] in sys.argv[1:]:
        audio, _ = sf.read(it["audio_path"], dtype="float32")
        np.save(out / f"{it['id']}.npy", run_stream(stack_embed(log_mel(audio, window, fb), w_pre), "very_low", step,
                                                   silence, n))
        print(it["id"], flush=True)
