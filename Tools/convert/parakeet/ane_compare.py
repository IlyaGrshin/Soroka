"""ANE vs CPU check of a static encoder function on real speech (with `soroka-bench runner-load --dump`).

    .venv/bin/python ane_compare.py feats <audio> <seconds> <bucket_mel_frames> <out.f16>   # prints the valid frames
    .venv/bin/python ane_compare.py diff <a.f32> <b.f32> <channels> <valid_encoder_frames>

feats: normalized log-mel of the first <seconds> of <audio> (Parakeet front-end), zero-padded to the bucket, raw fp16
[1, 128, T]. diff: per-frame correlation of two encoder dumps [1, C, T'] over the valid frames (min / mean / worst
frames) and max |Δ| — the first frames of a padded window are where a misplaced pad mask shows up.
"""

from __future__ import annotations

import sys

import numpy as np


def feats(audio: str, seconds: float, bucket: int, out: str) -> None:
    import soundfile as sf
    import common
    x, sr = sf.read(audio, dtype="float32")
    assert sr == 16000, sr
    x = x[: int(seconds * sr)]
    win, fb = common.frontend_arrays(common.SPECS["unified"])
    m = common.log_mel(x, win, fb)
    n = min(m.shape[1], bucket)
    buf = np.zeros((1, 128, bucket), np.float16)
    buf[0, :, :n] = m[:, :n]
    buf.tofile(out)
    print(n)


def diff(a: str, b: str, channels: int, valid: int) -> None:
    x = np.fromfile(a, np.float32).reshape(channels, -1)[:, :valid]
    y = np.fromfile(b, np.float32).reshape(channels, -1)[:, :valid]
    corr = np.array([np.corrcoef(x[:, t], y[:, t])[0, 1] for t in range(valid)])
    worst = np.argsort(corr)[:5]
    print(f"frames {valid}: corr min {corr.min():.5f} mean {corr.mean():.5f}; max|d| {np.abs(x - y).max():.3f}; "
          f"worst {[(int(t), round(float(corr[t]), 3)) for t in worst]}")


if __name__ == "__main__":
    if sys.argv[1] == "feats":
        feats(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        diff(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
