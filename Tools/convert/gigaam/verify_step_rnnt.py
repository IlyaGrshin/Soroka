"""Verify gigaam_v3_e2e_rnnt_step_fp16.aimodel (decoder + joint only) against the full fp16 asset.

    uv run gigaam/verify_step_rnnt.py

One child process (Core AI calls are crash-isolated):
  * step asset and fp16 asset (decoder/joint only) with cpu_only(); descriptors must match exactly;
  * fp16_ane buckets with preferred Neural Engine (one load) to encode the 12 TTS clips;
  * decoder_out / h / c / joint logits of both assets on identical inputs along the decode paths;
  * greedy tokens with step-asset decoder/joint vs fp16-asset decoder/joint vs PyTorch fp32.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from parity_rnnt import BLANK, WORK, CoreAIModel, bucket_for, feats_of, load_clips
from rnnt_common import BUCKETS, OUT, STEM, greedy_decode


def worker(job_path: str, result_path: str) -> None:
    # pickle only reads the job file this script wrote moments ago (trusted)
    job = pickle.loads(Path(job_path).read_bytes())
    res: dict = {"ok": False}
    try:
        step = CoreAIModel(str(OUT / f"{STEM}_step_fp16.aimodel"), "cpu")
        full = CoreAIModel(str(OUT / f"{STEM}_fp16.aimodel"), "cpu", ["decoder", "joint"])
        res["functions"] = sorted(step.fns)
        res["desc_equal"] = step.desc == {k: full.desc[k] for k in ("decoder", "joint")}
        res["desc"] = step.desc
        ane = CoreAIModel(str(OUT / f"{STEM}_fp16_ane.aimodel"), "ane", list(BUCKETS))
        res["load_s"] = {"step": step.load_s, "ane": ane.load_s}
        dmax = hcmax = jmax = 0.0
        jarg = jn = 0
        res["ids_step"], res["ids_full"] = [], []
        for feats in job["feats"]:
            enc = ane.encode(feats, static=bucket_for(feats.shape[1]))
            trace = []
            ids_s = greedy_decode(enc, step.dec_step, step.joint, BLANK, trace=trace)
            ids_f = greedy_decode(enc, full.dec_step, full.joint, BLANK)
            res["ids_step"].append(ids_s)
            res["ids_full"].append(ids_f)
            # identical inputs along the step-asset path: compare both assets call by call
            h = np.zeros((1, 1, 320), np.float32)
            c = np.zeros_like(h)
            decs = []
            for k in [BLANK] + ids_s:
                a, b = step.dec_step(k, h, c), full.dec_step(k, h, c)
                dmax = max(dmax, float(np.abs(a[0] - b[0]).max()))
                hcmax = max(hcmax, float(np.abs(a[1] - b[1]).max()), float(np.abs(a[2] - b[2]).max()))
                decs.append(a[0])
                h, c = a[1], a[2]
            for t, n, _ in trace:
                la, lb = step.joint(enc[t], decs[n]), full.joint(enc[t], decs[n])
                jmax = max(jmax, float(np.abs(la - lb).max()))
                jarg += int(la.argmax() == lb.argmax())
                jn += 1
        res |= {"dec_max": dmax, "hc_max": hcmax, "joint_max": jmax, "joint_argmax": jarg, "joint_n": jn}
        from parity_rnnt import median_time
        z = np.zeros(320, np.float32)
        res["timing"] = {"decoder_ms": median_time(lambda: step.dec_step(5, h * 0, h * 0), 300) * 1000,
                         "joint_ms": median_time(lambda: step.joint(z, z), 300) * 1000}
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        import traceback
        res["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    Path(result_path).write_bytes(pickle.dumps(res))


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        return worker(sys.argv[2], sys.argv[3])
    clips = [c for c in load_clips() if c["set"] == "tts_ru"]
    feats = [feats_of(c["audio"]) for c in clips]
    summary = json.loads((OUT / "parity_rnnt_results.json").read_text())
    idx = {cid: i for i, cid in enumerate(summary["clips"])}
    vocab = json.loads((OUT / "vocab.json").read_text())
    from rnnt_common import detokenize
    torch_hyps = [summary["torch"]["hyps"][idx[c["id"]]] for c in clips]
    WORK.mkdir(parents=True, exist_ok=True)
    jp, rp = WORK / "step.job.pkl", WORK / "step.res.pkl"
    jp.write_bytes(pickle.dumps({"feats": feats}))
    p = subprocess.run([sys.executable, __file__, "--worker", str(jp), str(rp)], capture_output=True, text=True)
    if p.returncode != 0:
        print(f"worker died (exit {p.returncode})\n" + "\n".join(p.stderr.strip().splitlines()[-15:]))
        return
    res = pickle.loads(rp.read_bytes())
    if not res["ok"]:
        print(res["error"])
        return
    print(f"functions {res['functions']}; descriptors equal to fp16 asset: {res['desc_equal']}")
    print(json.dumps(res["desc"]))
    print(f"load: step {res['load_s']['step']:.1f}s, fp16_ane (ANE) {res['load_s']['ane']:.1f}s")
    print(f"step vs fp16 asset on identical inputs: decoder_out max|d| {res['dec_max']:.3g}, "
          f"h/c {res['hc_max']:.3g}; joint logits max|d| {res['joint_max']:.3g}, argmax "
          f"{res['joint_argmax']}/{res['joint_n']}")
    same_sf = sum(a == b for a, b in zip(res["ids_step"], res["ids_full"]))
    hyps = [detokenize(i, vocab) for i in res["ids_step"]]
    same_t = sum(h == t for h, t in zip(hyps, torch_hyps))
    print(f"greedy tokens (fp16_ane encoder on ANE): step == fp16-asset {same_sf}/{len(clips)}; "
          f"text == PyTorch fp32 {same_t}/{len(clips)}")
    for c, h, t in zip(clips, hyps, torch_hyps):
        print(f"  {c['id']}: {h}" + ("" if h == t else f"   [torch: {t}]"))
    print(f"step asset timing (CPU): decoder {res['timing']['decoder_ms']:.2f} ms, joint {res['timing']['joint_ms']:.2f} ms")
    summary["step_fp16_verify"] = {k: res[k] for k in ("desc_equal", "dec_max", "hc_max", "joint_max", "joint_argmax",
                                                       "joint_n", "timing", "load_s")} | {
        "ids_step_eq_full": same_sf, "text_eq_torch": same_t, "n": len(clips)}
    (OUT / "parity_rnnt_results.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
