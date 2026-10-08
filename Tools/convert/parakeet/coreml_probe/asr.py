"""Parakeet Unified EN, full recognizer per backend: offline static buckets and the 560 ms streaming window, greedy
RNN-T with the backend's own decoder/joint. Core ML (this probe) or Core AI (the shipped v3 assets).

    uv run asr.py coreml out/ane_pal6_24l_multi.mlmodelc out/step_fp16.mlmodelc --mode offline|stream [--unit ne]
    ../.venv/bin/python asr.py coreai ../out/parakeet_unified_en_v3/parakeet_unified_en_ane_pal6.aimodel \
        ../out/parakeet_unified_en_v3/parakeet_unified_en_step_fp16.aimodel --mode offline|stream
    uv run asr.py compare <tag A> <tag B>          # encoder-output parity (per-frame cosine) + identical transcripts

-> out/asr/<tag>/hypotheses.jsonl (soroka-bench format: Bench/scripts/score.py), enc/<id>.npy (fp32 [frames, 640]:
the offline bucket's valid frames, or the decoded frames of every streaming hop concatenated), run.json (latency per
function, load time). Offline: each clip goes to the smallest bucket that holds it (5/15/30 s; > 30 s is truncated,
as the app splits long audio). Stream: parity.stream_windows (NeMo buffered streaming), features per window
(common.log_mel, normalized per window), zero-padded to 616 mel frames + `length`, as ParakeetEngine does.
One backend per process; the first Neural Engine load compiles, so wrap the command in watchdog.py.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from common import detokenize, encoder_frames, greedy_decode  # noqa: E402

REPO = HERE.parents[3]
MANIFEST = REPO / "Bench/manifests/fleurs_en_test_100.jsonl"
BUCKETS = {"encoder_5s": 500, "encoder_15s": 1500, "encoder_30s": 3000}
STREAM = ("encoder_stream_560ms", 616, (70, 2, 5))
BLANK = 1024


class CoreML:
    def __init__(self, enc_path, step_path, unit):
        import coremltools as ct
        self.ct, self.enc_path = ct, enc_path
        self.unit = {"cpu": ct.ComputeUnit.CPU_ONLY, "ne": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL}[unit]
        self.fns, self.load_s, self.keep = {}, {}, []
        t0 = time.perf_counter()
        self.dec = ct.models.CompiledMLModel(step_path, compute_units=ct.ComputeUnit.CPU_ONLY, function_name="decoder")
        self.jnt = ct.models.CompiledMLModel(step_path, compute_units=ct.ComputeUnit.CPU_ONLY, function_name="joint")
        self.load_s["step"] = round(time.perf_counter() - t0, 3)

    def _keep(self, feed):
        # Core ML releases input bindings lazily on a background queue: keep recent inputs alive (gigaam probe).
        self.keep.append(feed)
        if len(self.keep) > 256:
            del self.keep[:128]
        return feed

    def static(self, fn, x, n):
        if fn not in self.fns:
            t0 = time.perf_counter()
            multi = "multi" in Path(self.enc_path).name
            self.fns[fn] = self.ct.models.CompiledMLModel(self.enc_path, compute_units=self.unit,
                                                          function_name=fn if multi else None)
            self.load_s[fn] = round(time.perf_counter() - t0, 3)
        feed = self._keep({"features": x.astype(np.float16), "length": np.array([n], np.float16)})
        return np.asarray(self.fns[fn].predict(feed)["encoded"], np.float32).copy()

    def dec_step(self, tok, h, c):
        feed = self._keep({"token": np.array([[tok]], np.int32), "h": h.astype(np.float16),
                           "c": c.astype(np.float16)})
        o = self.dec.predict(feed)
        return (np.asarray(o["decoder_out"], np.float32)[0].copy(), np.asarray(o["h_out"], np.float32).copy(),
                np.asarray(o["c_out"], np.float32).copy())

    def joint(self, e, d):
        feed = self._keep({"encoder_frame": e[None].astype(np.float16), "decoder_out": d[None].astype(np.float16)})
        return np.asarray(self.jnt.predict(feed)["token_logits"], np.float32)[0].copy()


class CoreAI:
    def __init__(self, enc_path, step_path, unit):
        from parity import CoreAIModel
        self.enc = CoreAIModel(enc_path, "ane" if unit == "ne" else unit)
        self.step = CoreAIModel(step_path, "cpu")
        self.load_s = {"enc": round(self.enc.load_s, 3), "step": round(self.step.load_s, 3)}

    def static(self, fn, x, n):
        return self.enc(fn, features=x, length=np.array([n], np.float32))["encoded"].astype(np.float32)

    def dec_step(self, tok, h, c):
        return self.step.dec_step(tok, h, c)

    def joint(self, e, d):
        return self.step.joint(e, d)


def rows(manifest: Path, limit):
    out = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()][:limit]
    for r in out:
        p = Path(r["audio"])
        r["path"] = str(p if p.is_absolute() else (manifest.parent / p).resolve())
    return out


def run(args) -> None:
    import soundfile as sf
    from parity import stream_windows
    b = (CoreML if args.backend == "coreml" else CoreAI)(args.enc, args.step, args.unit)
    win, fb = common.frontend_arrays(common.SPECS["unified"])
    tag = args.tag or f"{args.backend}_{args.mode}"
    out = HERE / "out" / "asr" / tag
    (out / "enc").mkdir(parents=True, exist_ok=True)
    vocab = json.loads((common.OUT / "parakeet_unified_en" / "vocab.json").read_text())
    lat: dict[str, list[float]] = {}

    def static(fn, feats):
        t = BUCKETS.get(fn) or STREAM[1]
        n = feats.shape[1]
        x = np.zeros((1, 128, t), np.float32)
        x[0, :, :n] = feats
        t0 = time.perf_counter()
        y = b.static(fn, x, n)
        lat.setdefault(fn, []).append((time.perf_counter() - t0) * 1000)
        return y[0].T[: encoder_frames(n)]  # [T', 640]

    t_all = time.perf_counter()
    with (out / "hypotheses.jsonl").open("w") as f:
        for r in rows(args.manifest, args.limit):
            audio, sr = sf.read(r["path"], dtype="float32")
            assert sr == 16000
            if args.mode == "offline":
                audio = audio[: 30 * 16000]
                feats = common.log_mel(audio, win, fb)
                fn = next(k for k, t in BUCKETS.items() if feats.shape[1] <= t)
                enc = static(fn, feats)
                ids, _ = greedy_decode(enc, b.dec_step, b.joint, BLANK, [])
                encs = [enc]
            else:
                ids, state, encs = [], None, []
                for w, lf, nd in stream_windows(audio, *STREAM[2]):
                    e = static(STREAM[0], common.log_mel(w, win, fb))
                    e = e[lf:] if nd is None else e[lf: lf + nd]
                    encs.append(e)
                    o, state = greedy_decode(e, b.dec_step, b.joint, BLANK, [], state)
                    ids += o
            np.save(out / "enc" / f"{r['id']}.npy", np.concatenate(encs).astype(np.float32))
            text = detokenize(ids, vocab)
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "domain": r["domain"], "hyp": text,
                                "ref": r["ref_text"], "ref_punct": r.get("ref_punct_text"),
                                "engine": f"parakeet_probe:{tag}", "audio_s": 0, "compute_ms": 0},
                               ensure_ascii=False) + "\n")
    timing = {k: {"calls": len(v), "median_ms": round(statistics.median(v[1:] or v), 2),
                  "p95_ms": round(float(np.percentile(v[1:] or v, 95)), 2), "first_ms": round(v[0], 1)}
              for k, v in lat.items()}
    res = {"backend": args.backend, "enc": args.enc, "unit": args.unit, "mode": args.mode, "load_s": b.load_s,
           "timing": timing, "wall_s": round(time.perf_counter() - t_all, 1),
           "loadavg": [round(v, 2) for v in os.getloadavg()]}
    (out / "run.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)


def compare(a: str, b: str) -> None:
    da, db = HERE / "out" / "asr" / a, HERE / "out" / "asr" / b
    ha = {json.loads(x)["id"]: json.loads(x)["hyp"] for x in (da / "hypotheses.jsonl").read_text().splitlines()}
    hb = {json.loads(x)["id"]: json.loads(x)["hyp"] for x in (db / "hypotheses.jsonl").read_text().splitlines()}
    cos_mean, cos_min, mean_d, same = [], 1.0, [], 0
    for k in ha:
        x, y = np.load(da / "enc" / f"{k}.npy"), np.load(db / "enc" / f"{k}.npy")
        c = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-9)
        cos_mean.append(float(c.mean()))
        cos_min = min(cos_min, float(c.min()))
        mean_d.append(float(np.abs(x - y).mean()))
        same += ha[k] == hb.get(k)
    print(json.dumps({"a": a, "b": b, "clips": len(ha), "enc_mean_abs": round(float(np.mean(mean_d)), 4),
                      "frame_cos_mean": round(float(np.mean(cos_mean)), 5), "frame_cos_min": round(cos_min, 4),
                      "identical_transcripts": f"{same}/{len(ha)}"}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["coreml", "coreai", "compare"])
    ap.add_argument("enc")
    ap.add_argument("step")
    ap.add_argument("--mode", default="offline", choices=["offline", "stream"])
    ap.add_argument("--unit", default="ne")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag")
    args = ap.parse_args()
    if args.backend == "compare":
        return compare(args.enc, args.step)
    run(args)


if __name__ == "__main__":
    main()
