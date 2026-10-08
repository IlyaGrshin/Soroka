"""GigaAM RNN-T step (decoder + joint): Core ML `out/step_fp16.mlmodelc` vs the Core AI step asset, both on the CPU.

    uv run step_parity.py coreml out/step_fp16.mlmodelc --enc coreml_pal6multi_ne --tag step_coreml
    ../../.venv/bin/python step_parity.py coreai ../out/e2e_rnnt/gigaam_v3_e2e_rnnt_step_fp16.aimodel \
        --enc coreml_pal6multi_ne --tag step_coreai --replay step_coreml
    uv run step_parity.py compare step_coreml step_coreai

Greedy RNN-T (rnnt_common.greedy_decode, = GigaAM RNNTGreedyDecoding) over saved encoder outputs out/enc/<enc>/*.npy,
with decoder AND joint from the given backend. Saves ids per clip, the per-call inputs/outputs along its own path
(out/step/<tag>/calls.npz) and the median call latency. --replay <tag> also feeds that run's recorded inputs through
this backend (same inputs call by call) and stores the outputs for `compare`. One backend per process.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rnnt_common import greedy_decode  # noqa: E402

BLANK = 1024
STEP = HERE / "out" / "step"


class CoreML:
    def __init__(self, path):
        import coremltools as ct
        t0 = time.perf_counter()
        self.dec = ct.models.CompiledMLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY, function_name="decoder")
        self.jnt = ct.models.CompiledMLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY, function_name="joint")
        self.load_s = time.perf_counter() - t0
        self.keep = []  # Core ML releases input bindings lazily (see encode.py): keep inputs alive

    def decoder(self, tok, h, c):
        feed = {"token": np.array([[tok]], np.int32), "h": h.astype(np.float16), "c": c.astype(np.float16)}
        self.keep.append(feed)
        o = self.dec.predict(feed)
        return [np.asarray(o[k], np.float32).copy() for k in ("decoder_out", "h_out", "c_out")]

    def joint(self, e, d):
        feed = {"encoder_frame": e[None].astype(np.float16), "decoder_out": d[None].astype(np.float16)}
        self.keep.append(feed)
        return np.asarray(self.jnt.predict(feed)["token_logits"], np.float32)[0].copy()


class CoreAI:
    def __init__(self, path):
        from parity_rnnt import CoreAIModel
        self.m = CoreAIModel(path, "cpu", ["decoder", "joint"])
        self.load_s = self.m.load_s

    def decoder(self, tok, h, c):
        o = self.m("decoder", token=np.array([[tok]], np.int32), h=h, c=c)
        return [o[k].astype(np.float32) for k in ("decoder_out", "h_out", "c_out")]

    def joint(self, e, d):
        return self.m("joint", encoder_frame=e[None], decoder_out=d[None])["token_logits"][0].astype(np.float32)


def run(args) -> None:
    b = (CoreML if args.backend == "coreml" else CoreAI)(args.model)
    out = STEP / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rec = {"dec_in": [], "dec_out": [], "joint_in": [], "joint_out": []}
    tdec, tjoint = [], []

    def dec_step(tok, h, c):
        t0 = time.perf_counter()
        d, h2, c2 = b.decoder(tok, h, c)
        tdec.append((time.perf_counter() - t0) * 1000)
        rec["dec_in"].append(np.concatenate([[tok], h.ravel(), c.ravel()]).astype(np.float32))
        rec["dec_out"].append(np.concatenate([d.ravel(), h2.ravel(), c2.ravel()]))
        return d.ravel(), h2.reshape(1, 1, -1), c2.reshape(1, 1, -1)

    def joint(e, d):
        t0 = time.perf_counter()
        y = b.joint(e, d)
        tjoint.append((time.perf_counter() - t0) * 1000)
        rec["joint_in"].append(np.concatenate([e, d]).astype(np.float32))
        rec["joint_out"].append(y)
        return y

    ids = {}
    files = sorted((HERE / "out" / "enc" / args.enc).glob("*.npy"))[: args.limit]
    for f in files:
        ids[f.stem] = greedy_decode(np.load(f).astype(np.float32), dec_step, joint, BLANK)
    np.savez(out / "calls.npz", **{k: np.stack(v) for k, v in rec.items()})
    res = {"backend": args.backend, "model": args.model, "load_s": round(b.load_s, 3), "clips": len(files),
           "decoder_calls": len(tdec), "joint_calls": len(tjoint),
           "decoder_median_ms": round(statistics.median(tdec), 4), "joint_median_ms": round(statistics.median(tjoint), 4)}
    if args.replay:  # the other run's inputs, call by call
        r = np.load(STEP / args.replay / "calls.npz")
        dec = [np.concatenate([np.ravel(x) for x in b.decoder(int(v[0]), v[1:321].reshape(1, 1, 320),
                                                               v[321:].reshape(1, 1, 320))]) for v in r["dec_in"]]
        jo = [b.joint(v[:320], v[320:]) for v in r["joint_in"]]
        np.savez(out / f"replay_{args.replay}.npz", dec_out=np.stack(dec), joint_out=np.stack(jo))
    (out / "ids.json").write_text(json.dumps(ids))
    # transcripts in the soroka-bench format (Bench/scripts/score.py): the full recognizer = encoder run + this step
    import common
    from encode import MANIFEST, clips
    from rnnt_common import detokenize
    vocab = json.loads((common.OUT / "e2e_rnnt" / "vocab.json").read_text())
    rows = {r["id"]: r for r in clips(MANIFEST, None)}
    with (out / "hypotheses.jsonl").open("w") as f:
        for k, v in ids.items():
            r = rows[k]
            f.write(json.dumps({"id": k, "lang": r["lang"], "domain": r["domain"], "hyp": detokenize(v, vocab),
                                "ref": r["ref_text"], "ref_punct": r.get("ref_punct_text"),
                                "engine": f"gigaam_rnnt_probe:{args.tag}", "audio_s": 0, "compute_ms": 0},
                               ensure_ascii=False) + "\n")
    (out / "run.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


def compare(a: str, b: str) -> None:
    ra, rb = np.load(STEP / a / "calls.npz"), np.load(STEP / b / f"replay_{a}.npz")
    dd = np.abs(ra["dec_out"] - rb["dec_out"])
    jd = np.abs(ra["joint_out"] - rb["joint_out"])
    arg = (ra["joint_out"].argmax(1) == rb["joint_out"].argmax(1)).mean()
    ia, ib = json.loads((STEP / a / "ids.json").read_text()), json.loads((STEP / b / "ids.json").read_text())
    same = sum(ia[k] == ib[k] for k in ia)
    print(json.dumps({"decoder_calls": len(dd), "decoder_max_abs": float(dd.max()), "decoder_mean_abs": float(dd.mean()),
                      "joint_calls": len(jd), "joint_max_abs": float(jd.max()), "joint_mean_abs": float(jd.mean()),
                      "joint_argmax_agree": float(arg), "transcripts_identical": f"{same}/{len(ia)}"}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["coreml", "coreai", "compare"])
    ap.add_argument("model")
    ap.add_argument("other", nargs="?")
    ap.add_argument("--enc", default="coreml_pal6multi_ne")
    ap.add_argument("--tag")
    ap.add_argument("--replay")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.backend == "compare":
        compare(args.model, args.other)
    else:
        run(args)


if __name__ == "__main__":
    main()
