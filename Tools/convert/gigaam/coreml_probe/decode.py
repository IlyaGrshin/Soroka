"""Greedy RNN-T transcripts from saved encoder outputs + encoder parity between runs.

    uv run decode.py <tag> [<tag> …] --ref <tag>        # out/enc/<tag>/*.npy (encode.py)

Decoder/joint: PyTorch fp32 (rnnt_common.Decoder/Joint + greedy_decode, = GigaAM RNNTGreedyDecoding), the same for
every tag, so transcript differences come from the encoder only. Writes out/asr/<tag>/hypotheses.jsonl in the
soroka-bench format (score with Bench/scripts/score.py) and prints, per tag vs --ref: encoder mean|d|, max|d|, mean
and min per-frame cosine similarity, and how many transcripts are identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
import torch  # noqa: E402
from rnnt_common import Decoder, Joint, detokenize, greedy_decode, load_asr  # noqa: E402

from encode import MANIFEST, clips  # noqa: E402


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--ref")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args()
    asr, _ = load_asr()
    dec_m, joint_m = Decoder(asr).eval(), Joint(asr).eval()
    vocab = json.loads((common.OUT / "e2e_rnnt" / "vocab.json").read_text())
    blank = vocab["blank_id"]

    def dec_step(tok, h, c):
        with torch.no_grad():
            d, h2, c2 = dec_m(torch.tensor([[tok]], dtype=torch.int32), torch.from_numpy(h), torch.from_numpy(c))
        return d[0].numpy(), h2.numpy(), c2.numpy()

    def joint(e, d):
        with torch.no_grad():
            return joint_m(torch.from_numpy(e)[None], torch.from_numpy(d)[None])[0].numpy()

    rows = {r["id"]: r for r in clips(args.manifest, None)}
    hyps: dict[str, dict[str, str]] = {}
    for tag in dict.fromkeys(args.tags + ([args.ref] if args.ref else [])):
        d = HERE / "out" / "enc" / tag
        out = HERE / "out" / "asr" / tag
        out.mkdir(parents=True, exist_ok=True)
        hyps[tag] = {}
        with (out / "hypotheses.jsonl").open("w") as f:
            for p in sorted(d.glob("*.npy")):
                r = rows[p.stem]
                text = detokenize(greedy_decode(np.load(p), dec_step, joint, blank), vocab)
                hyps[tag][p.stem] = text
                f.write(json.dumps({"id": r["id"], "lang": r["lang"], "domain": r["domain"], "hyp": text,
                                    "ref": r["ref_text"], "ref_punct": r.get("ref_punct_text"),
                                    "engine": f"gigaam_rnnt_probe:{tag}", "audio_s": 0, "compute_ms": 0},
                                   ensure_ascii=False) + "\n")
        print(f"{tag}: {len(hyps[tag])} transcripts -> {out / 'hypotheses.jsonl'}", flush=True)
    if not args.ref:
        return
    report = {}
    for tag in args.tags:
        if tag == args.ref:
            continue
        mean_d, max_d, cos_mean, cos_min, same = [], 0.0, [], 1.0, 0
        for cid, text in hyps[tag].items():
            a = np.load(HERE / "out" / "enc" / tag / f"{cid}.npy")
            b = np.load(HERE / "out" / "enc" / args.ref / f"{cid}.npy")
            assert a.shape == b.shape, (cid, a.shape, b.shape)
            diff = np.abs(a - b)
            mean_d.append(float(diff.mean()))
            max_d = max(max_d, float(diff.max()))
            c = cos_rows(a, b)
            cos_mean.append(float(c.mean()))
            cos_min = min(cos_min, float(c.min()))
            same += text == hyps[args.ref].get(cid)
        n = len(hyps[tag])
        report[tag] = {"vs": args.ref, "clips": n, "enc_mean_abs_diff": round(float(np.mean(mean_d)), 4),
                       "enc_max_abs_diff": round(max_d, 3), "frame_cos_mean": round(float(np.mean(cos_mean)), 5),
                       "frame_cos_min": round(cos_min, 4), "identical_transcripts": f"{same}/{n}"}
        print(json.dumps(report[tag]), flush=True)
    (HERE / "out" / "asr" / f"parity_vs_{args.ref}.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
