"""Dump the GigaAM-v3 e2e_rnnt prediction network + joint weights for the Swift decoder.

    cd gigaam/coreml && uv run ../export_rnnt_weights.py [--out DIR]   # default: gigaam/out/e2e_rnnt_fused/
    (coreml/export.py --only aux writes the same files to coreml/out/fused/)

The Swift greedy decoder (`GigaAMRNNTEngine`, `RNNTStepMath`) runs the joint with Accelerate instead of one
model call per step (the LSTM weights stay in the file but are no longer read). Weights are written as the step model holds them (fp32 -> fp16), so
the Swift math reproduces the model's numerics up to accumulation order.

Layout (little-endian float16, row-major, concatenated in this order; offsets in the JSON):
  joint_w   [1025, 320]   head.joint.joint_net[1].weight
  joint_b   [1025]
  embed     [1025, 320]   head.decoder.embed.weight (row 1024 = blank = zeros)
  w_ih      [1280, 320]   LSTM gates i, f, g, o
  w_hh      [1280, 320]
  b         [1280]        bias_ih + bias_hh (summed in fp32, as the exported Decoder does, then fp16)
  pred_w    [320, 320]    head.joint.pred.weight
  pred_b    [320]

Also writes vocab_scores.json: the SentencePiece (unigram) piece log-probabilities, so the Swift side can
tokenize bias phrases with the model's own Viterbi segmentation (`SentencePieceEncoder`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rnnt_common import OUT, load_asr

FUSED = OUT.parent / "e2e_rnnt_fused"


def write_step_weights(asr, snap: Path, out: Path) -> None:
    """rnnt_step_weights.f16 + .json and vocab_scores.json into `out` (existing files are kept)."""
    scores_path = out / "vocab_scores.json"
    if not scores_path.exists():
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(snap / "tokenizer.model"))
        out.mkdir(parents=True, exist_ok=True)
        scores_path.write_text(json.dumps({
            "type": "sentencepiece unigram", "word_boundary": "\u2581",
            "pieces": [sp.id_to_piece(i) for i in range(sp.get_piece_size())],
            "scores": [sp.get_score(i) for i in range(sp.get_piece_size())],
            "unk_id": sp.unk_id(),
        }, ensure_ascii=False) + "\n")
        print(f"wrote {scores_path}")
    head = asr.head
    lstm = head.decoder.lstm
    tensors = {
        "joint_w": head.joint.joint_net[1].weight,
        "joint_b": head.joint.joint_net[1].bias,
        "embed": head.decoder.embed.weight,
        "w_ih": lstm.weight_ih_l0,
        "w_hh": lstm.weight_hh_l0,
        "b": lstm.bias_ih_l0 + lstm.bias_hh_l0,
        "pred_w": head.joint.pred.weight,
        "pred_b": head.joint.pred.bias,
    }
    out.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    layout = {}
    for name, t in tensors.items():
        a = t.detach().to(torch.float32).numpy().astype(np.float16)
        layout[name] = {"offset": len(blob) // 2, "shape": list(a.shape)}
        blob += a.astype("<f2").tobytes()
    assert not np.asarray(tensors["embed"].detach()[1024]).any(), "blank embedding must be zero"
    path = out / "rnnt_step_weights.f16"
    if path.exists():
        print(f"{path} exists; not overwriting")
        return
    path.write_bytes(bytes(blob))
    (out / "rnnt_step_weights.json").write_text(json.dumps({
        "source": "ai-sage/GigaAM-v3 revision e2e_rnnt (MIT)",
        "dtype": "float16", "hidden": 320, "vocab": 1025, "blank_id": 1024, "tensors": layout,
    }, indent=1) + "\n")
    print(f"wrote {path} ({len(blob) / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FUSED)
    out = ap.parse_args().out
    asr, snap = load_asr()
    write_step_weights(asr, snap, out)


if __name__ == "__main__":
    main()
