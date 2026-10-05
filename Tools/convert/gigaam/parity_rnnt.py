"""Parity, CER/WER and timings of the GigaAM-v3 e2e_rnnt Core AI export vs PyTorch.

    uv run gigaam/parity_rnnt.py [--variants fp16 int8 fp16_ane] [--runs 20]

Data: Bench/data/tts (refs: Bench/manifests/tts_smoke_ru.jsonl `ref_text`) and the first 50 items of
golos_crowd_test_1k.jsonl and golos_farfield_test.jsonl (audio paths relative to the manifest).
CER/WER: lowercase, punctuation stripped, ё -> е.

PyTorch reference: fp32 checkpoint on CPU. `official` = the original pipeline (torchaudio front-end,
ConformerEncoder, RNNTGreedyDecoding); `torch` = numpy front-end (what Swift reproduces) + the
export wrappers in fp32 (used for numeric parity, must equal `official`).
Also reported for comparison: PyTorch e2e_ctc on the same clips.

Every Core AI runtime call happens in a child process (`--worker`); inputs are validated against the
function descriptors (names, dtype, rank, static dims) before every call. fp16/int8: all functions
with SpecializationOptions.cpu_only(). fp16_ane: its static encoder buckets with preferred Neural
Engine (one load per run), decoder/joint from the fp16 asset with cpu_only(). GPU/default are
never used (MPSGraph aborts on this machine).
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

import common
from rnnt_common import (
    BUCKETS, OUT, SAMPLE_RATE, STEM, VARIANTS, cer_wer, detokenize, encoder_frames, greedy_decode,
)

BENCH = common.ROOT.parents[2] / "Bench"
WORK = common.CACHE / "parity_rnnt"
BLANK = 1024
SETS = (("tts_ru", "tts_smoke_ru.jsonl", None), ("golos_crowd", "golos_crowd_test_1k.jsonl", 50),
        ("golos_farfield", "golos_farfield_test.jsonl", 50))
TIMING_S = (5, 10, 15, 20, 30)


def load_clips() -> list[dict]:
    import soundfile as sf
    clips = []
    for tag, manifest, limit in SETS:
        mpath = BENCH / "manifests" / manifest
        lines = mpath.read_text().splitlines()[: limit or None]
        for line in lines:
            r = json.loads(line)
            audio, sr = sf.read((mpath.parent / r["audio"]).resolve(), dtype="float32")
            assert sr == SAMPLE_RATE, (r["id"], sr)
            if audio.ndim > 1:
                audio = audio.mean(1)
            clips.append({"id": r["id"], "set": tag, "ref": r["ref_text"], "audio": audio})
    return clips


def timing_audio(clips, seconds: int) -> np.ndarray:
    cat = np.concatenate([c["audio"] for c in clips if c["set"] == "tts_ru"])
    while len(cat) < seconds * SAMPLE_RATE:
        cat = np.concatenate([cat, cat])
    return cat[: seconds * SAMPLE_RATE]


# ---------------------------------------------------------------- Core AI ----

class CoreAIModel:
    """Synchronous wrapper; validates inputs against the function descriptors."""

    def __init__(self, path: str, units: str, functions: list[str] | None = None):
        import asyncio
        from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions
        self.loop = asyncio.new_event_loop()
        opts = {"cpu": SpecializationOptions.cpu_only,
                "ane": lambda: SpecializationOptions.from_preferred_compute_unit_kind(
                    ComputeUnitKind.neural_engine())}[units]()
        t0 = time.perf_counter()
        self.model = self.loop.run_until_complete(AIModel.load(path, specialization_options=opts))
        names = functions or list(self.model.function_names)
        self.fns = {n: self.model.load_function(n) for n in names}
        self.load_s = time.perf_counter() - t0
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
            if fn == "encoder" and k == "features" and not 16 <= a.shape[2] <= 4000:
                raise ValueError(f"encoder: T={a.shape[2]} outside [16, 4000]")
            arrs[k] = NDArray(a)
        out = self.loop.run_until_complete(self.fns[fn](arrs))
        return {k: v.numpy() for k, v in out.items()}

    def encode(self, feats: np.ndarray, static: str | None = None) -> np.ndarray:
        """feats [64, T] -> encoded [T', 320] float32."""
        n = feats.shape[1]
        if static is None:
            return self("encoder", features=feats[None])["encoded"][0].T.astype(np.float32)
        tb = BUCKETS[static]
        if n > tb:
            raise ValueError(f"{n} frames do not fit {static} ({tb})")
        x = np.zeros((1, feats.shape[0], tb), np.float32)
        x[0, :, :n] = feats
        enc = self(static, features=x, length=np.array([n], np.int32))["encoded"][0].T
        return enc[: encoder_frames(n)].astype(np.float32)

    def dec_step(self, tok, h, c):
        o = self("decoder", token=np.array([[tok]], np.int32), h=h, c=c)
        return o["decoder_out"][0].astype(np.float32), o["h_out"].astype(np.float32), o["c_out"].astype(np.float32)

    def joint(self, e, d):
        return self("joint", encoder_frame=e[None], decoder_out=d[None])["token_logits"][0].astype(np.float32)


def bucket_for(n_frames: int) -> str:
    return next(name for name, tb in BUCKETS.items() if tb >= n_frames)


def median_time(fn, runs: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def enc_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.abs(a - b)
    return float(d.max()), float(d.mean())


def teacher_forced(m, enc, ids, trace):
    """Replay the torch greedy path on Core AI decoder/joint (Core AI encoder frames): returns
    (argmax agreement count, number of joint calls, decoder_out per prefix)."""
    h = np.zeros((1, 1, 320), np.float32)
    c = np.zeros_like(h)
    dec, h, c = m.dec_step(BLANK, h, c)
    decs = [dec]
    for k in ids:
        dec, h, c = m.dec_step(k, h, c)
        decs.append(dec)
    agree = sum(int(np.argmax(m.joint(enc[t], decs[n])) == k) for t, n, k in trace)
    return agree, len(trace), np.stack(decs)


def worker(job_path: str, result_path: str) -> None:
    # pickle only reads the job file this script wrote moments ago (trusted)
    job = pickle.loads(Path(job_path).read_bytes())
    res: dict = {"ok": False, "stage": "load"}
    rp = Path(result_path)

    def checkpoint():
        rp.write_bytes(pickle.dumps(res))

    try:
        units = job["units"]
        m = CoreAIModel(job["asset"], "cpu")
        res["load_cpu_s"] = m.load_s
        enc_m = m
        if units == "ane":
            res["stage"] = "ane load"
            checkpoint()
            enc_m = CoreAIModel(job["enc_asset"], "ane", list(BUCKETS))
            res["load_ane_s"] = enc_m.load_s
        res["stage"] = "accuracy"
        checkpoint()
        out = res["clips"] = []
        for i, (feats, tref) in enumerate(zip(job["feats"], job["torch"])):
            r = {}
            if units == "cpu":
                enc = m.encode(feats)
                r["enc_dyn"] = enc_stats(enc, tref["enc"])
                agree, n, decs = teacher_forced(m, enc, tref["ids"], tref["trace"])
                r["tf_agree"], r["tf_n"] = agree, n
                r["dec_diff"] = float(np.abs(decs - tref["decs"]).max())
                r["ids_dyn"] = greedy_decode(enc, m.dec_step, m.joint, BLANK)
            b = bucket_for(feats.shape[1])
            r["bucket"] = b
            enc_s = enc_m.encode(feats, static=b)
            r["enc_static"] = enc_stats(enc_s, tref["enc"])
            r["ids_static"] = greedy_decode(enc_s, m.dec_step, m.joint, BLANK)
            out.append(r)
            if i % 20 == 0:
                checkpoint()
        if units == "cpu":  # isolated decoder/joint parity on identical (torch) inputs
            res["dec_probe"] = [m.dec_step(*p) for p, _ in job["dec_probes"]]
            res["joint_probe"] = [m.joint(*p) for p, _ in job["joint_probes"]]
        res["stage"] = "timing"
        checkpoint()
        runs = job["runs"]
        tim = res["timing"] = {}
        for s, feats in job["timing_feats"].items():
            cell = {}
            if units == "cpu":
                cell["dynamic"] = median_time(lambda: m.encode(feats), runs)
            name = f"encoder_{s}s"
            cell["static"] = median_time(lambda: enc_m.encode(feats, static=name), runs)
            if units == "cpu" and s in (5, 15):
                enc = m.encode(feats)
                cell["decode_loop"] = median_time(lambda: greedy_decode(enc, m.dec_step, m.joint, BLANK),
                                                  max(3, runs // 4), warmup=1)
                cell["tokens"] = len(greedy_decode(enc, m.dec_step, m.joint, BLANK))
                cell["frames"] = enc.shape[0]
            tim[s] = cell
        if units == "cpu":
            h = np.zeros((1, 1, 320), np.float32)
            z = np.zeros(320, np.float32)
            res["step_timing"] = {"decoder_s": median_time(lambda: m.dec_step(5, h, h), 300),
                                  "joint_s": median_time(lambda: m.joint(z, z), 300)}
        res["ok"] = True
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        import traceback
        res["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    checkpoint()


def spawn(job: dict, tag: str, timeout: int = 5400) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    jp, rp = WORK / f"{tag}.job.pkl", WORK / f"{tag}.res.pkl"
    jp.write_bytes(pickle.dumps(job))
    if rp.exists():
        rp.write_bytes(pickle.dumps({"ok": False, "stage": "not started"}))
    t0 = time.time()
    p = subprocess.run([sys.executable, __file__, "--worker", str(jp), str(rp)], capture_output=True,
                       text=True, timeout=timeout)
    res = pickle.loads(rp.read_bytes()) if rp.exists() else {"ok": False, "stage": "?"}
    if p.returncode != 0:
        tail = "\n".join((p.stderr or "").strip().splitlines()[-15:])
        res["ok"] = False
        res["error"] = (f"worker died (exit {p.returncode}) during '{res.get('stage')}' after "
                        f"{time.time() - t0:.0f}s\n{tail}")
    return res


# ---------------------------------------------------------------- reference ----

def torch_reference(clips, feats, runs):
    import torch
    from rnnt_common import Decoder, Encoder, Joint, load_asr
    asr, _ = load_asr()
    enc_m, dec_m, joint_m = Encoder(asr).eval(), Decoder(asr).eval(), Joint(asr).eval()

    def ds(tok, h, c):
        o, h2, c2 = dec_m(torch.tensor([[tok]], dtype=torch.int32), torch.from_numpy(h), torch.from_numpy(c))
        return o[0].numpy(), h2.numpy(), c2.numpy()

    def jj(a, b):
        return joint_m(torch.from_numpy(a)[None], torch.from_numpy(b)[None])[0].numpy()

    refs, official = [], []
    dec_probes, joint_probes = [], []
    with torch.inference_mode():
        for ci, (c, f) in enumerate(zip(clips, feats)):
            wav = torch.from_numpy(c["audio"])[None]
            e, el = asr(wav, torch.tensor([wav.shape[1]]))
            official.append(asr.decoding.decode(asr.head, e, el)[0])
            enc = enc_m(torch.from_numpy(f)[None])[0].T.numpy().copy()
            trace = []
            ids = greedy_decode(enc, ds, jj, BLANK, trace=trace)
            h = np.zeros((1, 1, 320), np.float32)
            cc = np.zeros_like(h)
            dec, h, cc = ds(BLANK, h, cc)
            decs = [dec]
            for k in ids:
                if ci < 12 and len(dec_probes) < 200:
                    dec_probes.append(((k, h, cc), ds(k, h, cc)))
                dec, h, cc = ds(k, h, cc)
                decs.append(dec)
            if ci < 12:
                for t, n, _ in trace[:40]:
                    joint_probes.append(((enc[t], decs[n]), jj(enc[t], decs[n])))
            refs.append({"enc": enc, "ids": ids, "trace": trace, "decs": np.stack(decs)})
        tim = {}
        for s in (5, 15):
            x = torch.from_numpy(feats_of(timing_audio(clips, s)))[None]
            tim[s] = median_time(lambda: enc_m(x), min(runs, 5), warmup=1)
    del asr
    return refs, official, dec_probes, joint_probes, tim


def ctc_reference(clips) -> list[str]:
    import torch
    asr, _ = common.load_asr()
    hyps = []
    with torch.inference_mode():
        for c in clips:
            wav = torch.from_numpy(c["audio"])[None]
            e, el = asr(wav, torch.tensor([wav.shape[1]]))
            hyps.append(asr.decoding.decode(asr.head, e, el)[0])
    return hyps


_FE = None


def feats_of(audio):
    global _FE
    if _FE is None:
        _FE = common.load_frontend_arrays()
    return common.log_mel(audio, *_FE)


# ---------------------------------------------------------------- main ----

def scores(clips, hyps) -> dict:
    out = {}
    for tag, _, _ in SETS + (("all", None, None),):
        idx = [i for i, c in enumerate(clips) if tag == "all" or c["set"] == tag]
        out[tag] = cer_wer([hyps[i] for i in idx], [clips[i]["ref"] for i in idx])
    return out


def fmt_scores(s: dict) -> str:
    return " | ".join(f"{k} CER {c:.2%} WER {w:.2%}" for k, (c, w) in s.items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["fp16"], choices=VARIANTS)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        return worker(*args.worker)

    vocab = json.loads((OUT / "vocab.json").read_text())
    clips = load_clips()
    feats = [feats_of(c["audio"]) for c in clips]
    assert all(16 <= f.shape[1] <= BUCKETS["encoder_30s"] for f in feats)
    print(f"{len(clips)} clips: " + ", ".join(f"{t} {sum(c['set'] == t for c in clips)}" for t, _, _ in SETS),
          flush=True)
    res_path = OUT / "parity_rnnt_results.json"
    summary: dict = json.loads(res_path.read_text()) if res_path.exists() else {}
    summary["clips"] = [c["id"] for c in clips]

    t0 = time.time()
    refs, official, dec_probes, joint_probes, ttim = torch_reference(clips, feats, args.runs)
    t_hyps = [detokenize(r["ids"], vocab) for r in refs]
    same = sum(a == b for a, b in zip(t_hyps, official))
    print(f"\n=== PyTorch fp32 e2e_rnnt ({time.time() - t0:.0f}s) ===")
    print(f"  numpy-front-end wrapper == official pipeline: {same}/{len(clips)}")
    for c, h, o in zip(clips, t_hyps, official):
        if c["set"] == "tts_ru" or h != o:
            print(f"  {c['id']}: {h}" + ("" if h == o else f"   [official: {o}]"))
    s_off, s_t = scores(clips, official), scores(clips, t_hyps)
    print("  official: " + fmt_scores(s_off))
    print("  wrapper : " + fmt_scores(s_t))
    print("  encoder fp32 CPU: " + ", ".join(f"{s}s {v * 1000:.0f} ms" for s, v in ttim.items()))
    summary["torch"] = {"official": official, "hyps": t_hyps, "scores_official": s_off, "scores": s_t,
                        "enc_timing": ttim}

    ctc = ctc_reference(clips)
    s_ctc = scores(clips, ctc)
    print("\n=== PyTorch fp32 e2e_ctc (for comparison) ===\n  " + fmt_scores(s_ctc))
    summary["ctc"] = {"hyps": ctc, "scores": s_ctc}

    timing_feats = {s: feats_of(timing_audio(clips, s)) for s in TIMING_S}
    for s, f in timing_feats.items():
        assert f.shape[1] == BUCKETS[f"encoder_{s}s"], (s, f.shape)
    tjob = [{"enc": r["enc"], "ids": r["ids"], "trace": r["trace"], "decs": r["decs"]} for r in refs]
    for variant in args.variants:
        # fp16/int8: everything with cpu_only. fp16_ane: static buckets with preferred Neural Engine
        # (tried once per asset), decoder/joint from the fp16 asset on CPU.
        enc_asset = OUT / f"{STEM}_{variant}.aimodel"
        asset = OUT / f"{STEM}_{'fp16' if variant == 'fp16_ane' else variant}.aimodel"
        for units in (["ane"] if variant == "fp16_ane" else ["cpu"]):
            tag = f"{variant}_{units}"
            print(f"\n=== {enc_asset.name} [{units}] ===", flush=True)
            t0 = time.time()
            res = spawn({"asset": str(asset), "enc_asset": str(enc_asset), "units": units, "feats": feats, "torch": tjob,
                         "dec_probes": dec_probes, "joint_probes": joint_probes,
                         "timing_feats": timing_feats, "runs": args.runs}, tag)
            print(f"  worker {time.time() - t0:.0f}s; stage {res.get('stage')}; ok {res.get('ok')}")
            if not res.get("ok"):
                print("  FAILED: " + res.get("error", "?"))
            summary[tag] = s = {"ok": res.get("ok"), "error": res.get("error"), "stage": res.get("stage")}
            if "load_cpu_s" in res:
                print(f"  load cpu_only {res['load_cpu_s']:.1f}s" +
                      (f", ane {res['load_ane_s']:.1f}s" if "load_ane_s" in res else ""))
                s["load"] = {k: res[k] for k in ("load_cpu_s", "load_ane_s") if k in res}
            cl = res.get("clips") or []
            if len(cl) != len(clips):
                print(f"  only {len(cl)}/{len(clips)} clips finished")
                if not cl:
                    continue
            sub = clips[: len(cl)]
            modes = (["dyn"] if units == "cpu" else []) + ["static"]
            for mode in modes:
                encs = [r[f"enc_{mode}"] for r in cl]
                hy = [detokenize(r[f"ids_{mode}"], vocab) for r in cl]
                ident = sum(r[f"ids_{mode}"] == ref["ids"] for r, ref in zip(cl, refs))
                sc = scores(sub, hy)
                mx = max(e[0] for e in encs)
                mean = float(np.mean([e[1] for e in encs]))
                print(f"  [{mode}] encoded max|d| {mx:.4f}, mean|d| {mean:.5f}; ids == torch {ident}/{len(cl)}")
                print(f"  [{mode}] " + fmt_scores(sc))
                for c, h, th in zip(sub, hy, t_hyps):
                    if h != th:
                        print(f"    {c['id']}: {h}\n    {'torch':>{len(c['id'])}}: {th}")
                s[mode] = {"enc_max": mx, "enc_mean": mean, "identical": ident, "n": len(cl),
                           "scores": sc, "hyps": hy}
            if units == "cpu":
                agree = sum(r["tf_agree"] for r in cl)
                n = sum(r["tf_n"] for r in cl)
                dd = max(r["dec_diff"] for r in cl)
                print(f"  teacher-forced joint argmax agreement {agree}/{n} = {agree / n:.4%}; "
                      f"decoder_out max|d| along path {dd:.4f}")
                s["teacher_forced"] = {"agree": agree, "n": n, "dec_out_max": dd}
                if "dec_probe" in res:
                    dmax = max(float(np.abs(a[0] - b[0]).max()) for a, (_, b) in zip(res["dec_probe"], dec_probes))
                    hmax = max(max(float(np.abs(a[1] - b[1]).max()), float(np.abs(a[2] - b[2]).max()))
                               for a, (_, b) in zip(res["dec_probe"], dec_probes))
                    jmax = max(float(np.abs(a - b).max()) for a, (_, b) in zip(res["joint_probe"], joint_probes))
                    jarg = sum(int(a.argmax() == b.argmax()) for a, (_, b) in zip(res["joint_probe"], joint_probes))
                    print(f"  isolated (torch inputs): decoder_out max|d| {dmax:.4f}, h/c max|d| {hmax:.4f} "
                          f"({len(dec_probes)} steps); joint logits max|d| {jmax:.4f}, argmax "
                          f"{jarg}/{len(joint_probes)}")
                    s["isolated"] = {"dec_out": dmax, "hc": hmax, "joint": jmax, "joint_argmax": jarg,
                                     "n_dec": len(dec_probes), "n_joint": len(joint_probes)}
            if "timing" in res:
                for sec, cell in res["timing"].items():
                    print(f"  {sec:>2}s: " + ", ".join(
                        f"{k} {v * 1000:.1f} ms" if k.endswith(("dynamic", "static", "loop")) else f"{k} {v}"
                        for k, v in cell.items()))
                s["timing"] = res["timing"]
            if "step_timing" in res:
                st = res["step_timing"]
                print(f"  decoder {st['decoder_s'] * 1000:.2f} ms/call, joint {st['joint_s'] * 1000:.2f} ms/call")
                s["step_timing"] = st
            res_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    res_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    print(f"\nsummary -> {res_path}")


if __name__ == "__main__":
    main()
