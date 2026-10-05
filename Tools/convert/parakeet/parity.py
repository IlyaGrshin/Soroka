"""Parity, end-to-end CER/WER and latency of the exported .aimodel variants vs the PyTorch reference.

    uv run parity.py --model ultra|unified [--variants fp16 int8 int4] [--runs 20] [--units default ane gpu cpu]

Audio: Bench/data/tts/*.wav (macOS `say` Milena/Samantha, refs in Bench/manifests/tts_smoke_{ru,en}.jsonl).
Ultra is evaluated on ru+en, Unified (English-only) on en.
Timing clips: ~5 s and ~15 s made by concatenating the TTS clips.

All Core AI work runs in a child process (`parity.py --worker ...`): the Core AI runtime can abort the
whole process (Swift assertion -> SIGTRAP), so the parent survives and records the failure. Inputs are
validated against each function's descriptor (names, dtype, rank/static dims) before every call.
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    encoder_frames, CACHE, OUT, ROOT, SAMPLE_RATE, SPECS, STREAM_CONTEXTS, VARIANTS, build_vocab, cer_wer, detokenize,
    greedy_decode,
)

from export import OFFLINE_BUCKETS  # noqa: E402

BENCH = ROOT.parents[2] / "Bench"
F = 1280  # samples per encoder frame


# ------------------------------------------------------------------ data ----

def load_clips(langs: list[str]) -> list[dict]:
    import soundfile as sf
    clips = []
    for lang in langs:
        for line in (BENCH / "manifests" / f"tts_smoke_{lang}.jsonl").read_text().splitlines():
            r = json.loads(line)
            wav = (BENCH / "manifests" / r["audio"]).resolve()
            audio, sr = sf.read(wav, dtype="float32")
            assert sr == SAMPLE_RATE
            clips.append({"id": r["id"], "lang": lang, "ref": r["ref_text"], "audio": audio})
    return clips


def timing_audio(clips: list[dict], seconds: int) -> np.ndarray:
    gap = np.zeros(SAMPLE_RATE // 5, np.float32)
    cat = np.concatenate([x for c in clips for x in (c["audio"], gap)])
    while len(cat) < seconds * SAMPLE_RATE:
        cat = np.concatenate([cat, cat])
    return cat[: seconds * SAMPLE_RATE]


def stream_windows(audio: np.ndarray, left: int, chunk: int, right: int):
    """NeMo StreamingBatchedAudioBuffer + speech_to_text_streaming_infer_rnnt loop (batch 1).
    Yields (window_samples, left_frames, n_decode_frames or None for 'to the end')."""
    n = len(audio)
    exp_total = (left + chunk + right) * F
    l = c = r = 0
    buf = np.zeros(0, np.float32)
    left_s, right_s = 0, min((chunk + right) * F, n)
    while left_s < n:
        add = audio[left_s:right_s]
        is_last = right_s >= n
        buf = np.concatenate([buf, add])
        l += c
        c = 0
        r += len(add)
        if is_last:
            c, r = r, 0
        elif r > chunk * F:
            c = chunk * F
            r -= chunk * F
        extra = max(l + c + r - exp_total, 0)
        l -= extra
        if extra:
            buf = buf[extra:]
        yield buf.copy(), l // F, (None if is_last else c // F)
        left_s = right_s
        right_s = min(right_s + chunk * F, n)


# ------------------------------------------------------------- torch side ----

class TorchRef:
    def __init__(self, spec):
        import torch
        from common import load_model
        self.torch = torch
        self.spec = spec
        self.model = load_model(spec)

    def encode(self, feats: np.ndarray, context=None) -> np.ndarray:
        t = self.torch
        with t.no_grad():
            ctx = None if context is None else t.tensor(context, dtype=t.int32)
            e = self.model.encoder_projector(self.model.encoder(t.from_numpy(feats)[None], ctx))
        return e[0].numpy()  # [T', 640]

    def dec_step(self, tok, h, c):
        t = self.torch
        with t.no_grad():
            o, h2, c2 = self.model.decoder.step(t.tensor([[tok]]), t.from_numpy(h), t.from_numpy(c))
            return self.model.decoder_projector(o)[0].numpy(), h2.numpy(), c2.numpy()

    def joint(self, e, d):
        with self.torch.no_grad():
            return self.model.joint(self.torch.from_numpy(e), self.torch.from_numpy(d)).numpy()


# ------------------------------------------------------------- Core AI worker ----

class CoreAIModel:
    """Synchronous wrapper; validates inputs against the function descriptors."""

    def __init__(self, path: str, units: str):
        import asyncio
        from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions
        self.loop = asyncio.new_event_loop()
        opts = None
        if units != "default":
            opts = {"cpu": lambda: SpecializationOptions.cpu_only(),
                    "ane": lambda: SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()),
                    "gpu": lambda: SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu()),
                    }[units]()
        t0 = time.perf_counter()
        self.model = self.loop.run_until_complete(
            AIModel.load(path) if opts is None else AIModel.load(path, specialization_options=opts))
        self.fns = {n: self.model.load_function(n) for n in self.model.function_names}
        self.load_s = time.perf_counter() - t0
        self.static_model: CoreAIModel | None = None  # ANE instance used only for static buckets
        self.desc = {}
        for n, f in self.fns.items():
            d = f.desc
            self.desc[n] = {i: (str(d.input_descriptor(i).dtype), list(d.input_descriptor(i).shape))
                            for i in d.input_names}

    def __call__(self, fn: str, **inputs) -> dict:
        from coreai.runtime import NDArray
        spec = self.desc[fn]
        if set(inputs) != set(spec):
            raise ValueError(f"{fn}: inputs {sorted(inputs)} != {sorted(spec)}")
        arrs = {}
        for k, v in inputs.items():
            dtype, shape = spec[k]
            a = np.ascontiguousarray(np.asarray(v).astype(np.dtype(dtype)))
            if a.ndim != len(shape) or any(s >= 0 and s != x for s, x in zip(shape, a.shape)):
                raise ValueError(f"{fn}.{k}: shape {a.shape} incompatible with {shape}")
            arrs[k] = NDArray(a)
        out = self.loop.run_until_complete(self.fns[fn](arrs))
        return {k: v.numpy() for k, v in out.items()}

    # transducer pieces in the shape greedy_decode expects
    def encode(self, feats, context=None, static: str | None = None):
        """static: name of a static-shape bucket; features are zero-padded to its T + `length`."""
        if static is not None and self.static_model is not None:
            return self.static_model.encode(feats, context, static)
        if static is not None:
            t_static = self.desc[static]["features"][1][2]
            n = feats.shape[1]
            if n > t_static:
                raise ValueError(f"{n} mel frames do not fit bucket {static} ({t_static})")
            x = np.zeros((1, feats.shape[0], t_static), np.float32)
            x[0, :, :n] = feats
            enc = self(static, features=x, length=np.array([n], np.int32))["encoded"][0].T
            return enc[: encoder_frames(n)].astype(np.float32)
        if context is None:
            return self("encoder", features=feats[None])["encoded"][0].T.astype(np.float32)
        return self("encoder_stream", features=feats[None],
                    att_context=np.asarray(context, np.int32))["encoded"][0].T.astype(np.float32)

    def dec_step(self, tok, h, c):
        o = self("decoder", token=np.array([[tok]], np.int32), h=h, c=c)
        return o["decoder_out"][0].astype(np.float32), o["h_out"].astype(np.float32), o["c_out"].astype(np.float32)

    def joint(self, e, d):
        o = self("joint", encoder_frame=e[None], decoder_out=d[None])
        parts = [o["token_logits"][0]] + ([o["duration_logits"][0]] if "duration_logits" in o else [])
        return np.concatenate(parts).astype(np.float32)


def median_time(fn, runs: int, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def run_stream(m, feats_fn, audio, ctx, blank, durations, static=None):
    ids, state = [], None
    for win, lf, nd in stream_windows(audio, *ctx):
        enc = m.encode(feats_fn(win), ctx, static) if static else m.encode(feats_fn(win), ctx)
        enc = enc[lf:] if nd is None else enc[lf: lf + nd]
        out, state = greedy_decode(enc, m.dec_step, m.joint, blank, durations, state)
        ids += out
    return ids


def worker(job_path: str, result_path: str) -> None:
    # pickle is only used for job/result files this script itself wrote moments ago (trusted)
    job = pickle.loads(Path(job_path).read_bytes())
    res: dict = {"ok": False}
    try:
        # decoder/joint and dynamic-shape functions always on CPU; with units="ane" a second
        # instance (preferred Neural Engine) serves only the static-shape encoder buckets.
        m = CoreAIModel(job["asset"], "cpu")
        res["load_s"] = m.load_s
        if job["units"] != "cpu":
            m.static_model = CoreAIModel(job["asset"], job["units"])
            res["load_s"] = m.static_model.load_s
        blank, durs = job["blank"], job["durations"]
        if job["full"]:
            res["encoded"], res["ids"] = [], []
            for feats in job["feats"]:
                enc = m.encode(feats)
                res["encoded"].append(enc)
                res["ids"].append(greedy_decode(enc, m.dec_step, m.joint, blank, durs)[0])
            # per-function parity on the recorded torch probes
            res["dec_probe"] = [m.dec_step(*p) for p in job["dec_probes"]]
            res["joint_probe"] = [m.joint(*p) for p in job["joint_probes"]]
            # static (ANE) buckets: smallest offline bucket that fits each clip
            res["static_ids"], res["static_encoded"] = [], []
            for feats in job["feats"]:
                b = next(n for n, t in job["offline_buckets"].items() if t >= feats.shape[1])
                enc = m.encode(feats, static=b)
                res["static_encoded"].append(enc)
                res["static_ids"].append(greedy_decode(enc, m.dec_step, m.joint, blank, durs)[0])
            if job.get("stream"):
                from common import frontend_arrays, log_mel, SPECS
                win, fb = frontend_arrays(SPECS[job["model"]])

                def feats_fn(a):
                    return log_mel(a, win, fb)
                res["stream_ids"] = {}
                for cname, ctx in job["stream"].items():
                    if job["units"] == "cpu":  # dynamic function: CPU job only
                        res["stream_ids"][cname] = [run_stream(m, feats_fn, a, ctx, blank, durs)
                                                    for a in job["stream_audio"]]
                    res["stream_ids"][cname + "_static"] = [
                        run_stream(m, feats_fn, a, ctx, blank, durs, static=f"encoder_stream_{cname}")
                        for a in job["stream_audio"]]
        # timings
        runs = job["runs"]
        res["timing"] = {}
        for name, feats in job["timing_feats"].items():
            te = median_time(lambda: m.encode(feats), runs) if job["units"] == "cpu" else float("nan")
            ts = median_time(lambda: m.encode(feats, static=f"encoder_{name}"), runs)
            enc = m.encode(feats)
            td = median_time(lambda: greedy_decode(enc, m.dec_step, m.joint, blank, durs), runs, warmup=1)
            n_tok = len(greedy_decode(enc, m.dec_step, m.joint, blank, durs)[0])
            res["timing"][name] = {"encoder_s": te, "encoder_static_s": ts, "decode_s": td,
                                   "frames": enc.shape[0], "tokens": n_tok}
        if job.get("stream_window_feats") is not None:
            res["stream_timing"] = {}
            for cname, (ctx, feats) in job["stream_window_feats"].items():
                if job["units"] == "cpu":
                    res["stream_timing"][cname] = median_time(lambda: m.encode(feats, ctx), runs)
                res["stream_timing"][cname + "_static"] = median_time(
                    lambda: m.encode(feats, ctx, f"encoder_stream_{cname}"), runs)
        h = np.zeros((2, 1, 640), np.float32)
        res["step_timing"] = {
            "decoder_s": median_time(lambda: m.dec_step(blank, h, h), 200),
            "joint_s": median_time(lambda: m.joint(np.zeros(640, np.float32), np.zeros(640, np.float32)), 200),
        }
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        import traceback
        res["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    Path(result_path).write_bytes(pickle.dumps(res))


def spawn(job: dict, tag: str, timeout: int = 3600) -> dict:
    d = CACHE / "parity_jobs"
    d.mkdir(parents=True, exist_ok=True)
    jp, rp = d / f"{tag}.job.pkl", d / f"{tag}.res.pkl"
    rp.unlink(missing_ok=True)
    jp.write_bytes(pickle.dumps(job))
    t0 = time.time()
    p = subprocess.run([sys.executable, __file__, "--worker", str(jp), str(rp)], capture_output=True, text=True,
                       timeout=timeout)
    if not rp.exists():
        tail = "\n".join((p.stderr or "").strip().splitlines()[-15:])
        return {"ok": False, "error": f"worker died (exit {p.returncode}, signal crash?) after "
                                      f"{time.time() - t0:.0f}s\n{tail}"}
    return pickle.loads(rp.read_bytes())


# ------------------------------------------------------------------ main ----

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPECS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--runs", type=int, default=20)
    # NB: no "default"/"gpu" by default: GPU (Metal/MPSGraph) crashed Python on this machine.
    ap.add_argument("--units", nargs="+", default=["cpu", "ane"], choices=["cpu", "ane", "gpu", "default"])
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        return worker(*args.worker)

    from common import frontend_arrays, log_mel
    spec = SPECS[args.model]
    vocab = build_vocab(spec)
    blank, durs = spec.cfg.blank_id, spec.cfg.durations
    win, fb = frontend_arrays(spec)
    langs = ["ru", "en"] if args.model == "ultra" else ["en"]
    clips = load_clips(langs)
    feats = [log_mel(c["audio"], win, fb) for c in clips]
    refs = [c["ref"] for c in clips]
    timing = {f"{s}s": log_mel(timing_audio(clips, s), win, fb) for s in (5, 15)}
    log = {"model": spec.key, "clips": [c["id"] for c in clips]}

    print(f"=== {spec.key}: PyTorch fp32 reference ({len(clips)} clips) ===", flush=True)
    ref = TorchRef(spec)
    t_enc = [ref.encode(f) for f in feats]
    t_ids = [greedy_decode(e, ref.dec_step, ref.joint, blank, durs)[0] for e in t_enc]
    t_hyp = [detokenize(i, vocab) for i in t_ids]
    for c, h in zip(clips, t_hyp):
        print(f"  {c['id']}: {h}")
    cer, wer = cer_wer(t_hyp, refs)
    print(f"  torch fp32: CER {cer:.2%}  WER {wer:.2%}")
    log["torch"] = {"hyps": t_hyp, "cer": cer, "wer": wer}
    tt = {}
    for name, f in timing.items():
        tt[name] = median_time(lambda: ref.encode(f), min(args.runs, 5), warmup=1)
        print(f"  torch fp32 CPU encoder {name}: {tt[name] * 1000:.0f} ms")
    log["torch"]["encoder_s"] = tt

    # probes for decoder/joint parity: real states/outputs from a torch decode
    rng = np.random.default_rng(0)
    h = np.zeros((2, 1, 640), np.float32)
    dec_probes, joint_probes = [], []
    d0, h1, c1 = ref.dec_step(blank, h, h)
    dec_probes.append((blank, h, h))
    for tok in t_ids[0][:6]:
        dec_probes.append((tok, h1, c1))
        d1, h1, c1 = ref.dec_step(tok, h1, c1)
    for t in range(0, t_enc[0].shape[0], 3):
        joint_probes.append((t_enc[0][t], d0))
    t_dec = [ref.dec_step(*p) for p in dec_probes]
    t_joint = [ref.joint(*p) for p in joint_probes]

    stream_ctx = {k: v for k, v in STREAM_CONTEXTS.items()} if spec.streaming else None
    t_stream = {}
    stream_window_feats = None
    if spec.streaming:
        for cname, ctx in stream_ctx.items():
            t_stream[cname] = [detokenize(run_stream(ref, lambda a: log_mel(a, win, fb), c["audio"], ctx, blank, durs),
                                          vocab) for c in clips]
            cer_s, wer_s = cer_wer(t_stream[cname], refs)
            print(f"  torch streaming {cname} {ctx}: CER {cer_s:.2%} WER {wer_s:.2%}")
            log["torch"][f"stream_{cname}"] = {"hyps": t_stream[cname], "cer": cer_s, "wer": wer_s}
        # one steady-state window per context for per-hop timing
        long = timing_audio(clips, 15)
        stream_window_feats = {}
        for cname, ctx in stream_ctx.items():
            w = list(stream_windows(long, *ctx))[-3][0]
            stream_window_feats[cname] = (ctx, log_mel(w, win, fb))
        nemo_json = CACHE / "nemo_ref_unified.json"
        if nemo_json.exists():
            nemo = json.loads(nemo_json.read_text())
            arr = np.load(CACHE / "nemo_ref_unified.npz")
            rows = []
            for c, f, e, ids in zip(clips, feats, t_enc, t_ids):
                name = c["id"].replace("tts_", "")
                if name not in nemo:
                    continue
                nf, ne = arr[f"{name}/features"], arr[f"{name}/encoded"]
                rows.append((float(np.abs(nf - f).max()), float(np.abs(ne - e).max() / np.abs(ne).max()),
                             ids == nemo[name]["offline_ids"],
                             *[t_stream[k][clips.index(c)] == nemo[name][f"stream_{k}_text"] for k in stream_ctx]))
            if rows:
                r = np.array(rows, dtype=object)
                print(f"  vs NeMo ({len(rows)} clips): front-end max|d| {max(r[:, 0]):.1e}, encoder rel max|d| "
                      f"{max(r[:, 1]):.1e}, offline ids identical {sum(r[:, 2])}/{len(rows)}, streaming text "
                      "identical " + ", ".join(f"{k} {sum(r[:, 3 + i])}/{len(rows)}" for i, k in enumerate(stream_ctx)))
                log["vs_nemo"] = rows

    log["variants"] = {}
    for variant in args.variants:
        asset = str(OUT / spec.key / f"{spec.stem}_{variant}.aimodel")
        if not Path(asset).exists():
            print(f"\n=== {variant}: missing {asset}")
            continue
        size = subprocess.run(["du", "-sh", asset], capture_output=True, text=True).stdout.split()[0]
        print(f"\n=== {Path(asset).name} ({size}) ===", flush=True)
        vlog = {"size": size, "units": {}}
        for units in args.units:
            full = True
            job = {"asset": asset, "units": units, "full": full, "model": args.model, "blank": blank,
                   "durations": durs, "feats": feats, "dec_probes": dec_probes, "joint_probes": joint_probes,
                   "offline_buckets": OFFLINE_BUCKETS,
                   "timing_feats": timing, "runs": args.runs, "stream": stream_ctx if full else None,
                   "stream_audio": [c["audio"] for c in clips], "stream_window_feats": stream_window_feats}
            res = spawn(job, f"{spec.key}_{variant}_{units}")
            if not res.get("ok"):
                print(f"  [{units}] FAILED: {res.get('error')}")
                vlog["units"][units] = {"error": res.get("error")}
                continue
            u = {"load_s": res["load_s"], "timing": res["timing"], "step_timing": res["step_timing"],
                 "stream_timing": res.get("stream_timing")}
            if full:
                diffs = [float(np.abs(a - b).max()) for a, b in zip(res["encoded"], t_enc)]
                rel = [d / float(np.abs(b).max()) for d, b in zip(diffs, t_enc)]
                mean_d = float(np.mean([np.abs(a - b).mean() for a, b in zip(res["encoded"], t_enc)]))
                dd = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(res["dec_probe"], t_dec))
                dh = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(res["dec_probe"], t_dec))
                jd = max(float(np.abs(a - b).max()) for a, b in zip(res["joint_probe"], t_joint))
                n_vocab = blank + 1
                jarg = np.mean([np.argmax(a[:n_vocab]) == np.argmax(b[:n_vocab])
                                for a, b in zip(res["joint_probe"], t_joint)])
                hyps = [detokenize(i, vocab) for i in res["ids"]]
                same = sum(a == b for a, b in zip(res["ids"], t_ids))
                cer, wer = cer_wer(hyps, refs)
                cer_t, _ = cer_wer(hyps, t_hyp)
                print(f"  encoder max|d| {max(diffs):.3f} (rel {max(rel):.2e}, mean|d| {mean_d:.4f}); decoder_out max|d| {dd:.4f}, "
                      f"h max|d| {dh:.4f}; joint logits max|d| {jd:.3f}, argmax agree {jarg:.0%}")
                for c, hh, th in zip(clips, hyps, t_hyp):
                    print(f"  {c['id']}: {hh}" + ("" if hh == th else f"   [torch: {th}]"))
                print(f"  CER {cer:.2%}  WER {wer:.2%}  (CER vs torch hyps {cer_t:.2%}; "
                      f"ids identical to torch {same}/{len(clips)})")
                u |= {"enc_maxdiff": max(diffs), "enc_meandiff": mean_d, "enc_rel": max(rel), "dec_maxdiff": dd, "h_maxdiff": dh,
                      "joint_maxdiff": jd, "joint_argmax": float(jarg), "hyps": hyps, "cer": cer, "wer": wer,
                      "identical": same, "cer_vs_torch": cer_t}
                sdiff = max(float(np.abs(a - b).max()) for a, b in zip(res["static_encoded"], t_enc))
                s_same = sum(a == b for a, b in zip(res["static_ids"], t_ids))
                s_hyps = [detokenize(i, vocab) for i in res["static_ids"]]
                s_cer, s_wer = cer_wer(s_hyps, refs)
                print(f"  static buckets (padded + length mask): encoder max|d| {sdiff:.3f}; CER {s_cer:.2%} "
                      f"WER {s_wer:.2%}; ids identical to torch {s_same}/{len(clips)}")
                u |= {"static_enc_maxdiff": sdiff, "static_identical": s_same, "static_cer": s_cer,
                      "static_wer": s_wer}
                for cname, ids_list in (res.get("stream_ids") or {}).items():
                    sh = [detokenize(i, vocab) for i in ids_list]
                    cs, ws = cer_wer(sh, refs)
                    same_s = sum(a == b for a, b in zip(sh, t_stream[cname.removesuffix("_static")]))
                    print(f"  streaming {cname}: CER {cs:.2%} WER {ws:.2%} (identical to torch streaming "
                          f"{same_s}/{len(sh)})")
                    u[f"stream_{cname}"] = {"hyps": sh, "cer": cs, "wer": ws, "identical": same_s}
            cells = []
            for name, t in res["timing"].items():
                cells.append(f"{name}: enc dyn {t['encoder_s'] * 1000:6.1f} / static "
                             f"{t['encoder_static_s'] * 1000:6.1f} ms + decode {t['decode_s'] * 1000:6.1f} ms "
                             f"({t['frames']} fr, {t['tokens']} tok)")
            st = res["step_timing"]
            line = f"  [{units:>7}] load {res['load_s']:.1f}s | " + " | ".join(cells) + \
                f" | dec step {st['decoder_s'] * 1000:.2f} ms, joint {st['joint_s'] * 1000:.2f} ms"
            if res.get("stream_timing"):
                line += " | stream hop " + ", ".join(f"{k} {v * 1000:.1f} ms" for k, v in res["stream_timing"].items())
            print(line, flush=True)
            vlog["units"][units] = u
        log["variants"][variant] = vlog
    (OUT / spec.key / "parity_results.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
