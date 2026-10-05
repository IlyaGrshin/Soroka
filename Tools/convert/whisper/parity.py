"""Parity, end-to-end CER/WER and latency of the exported Whisper .aimodel variants.

    uv run parity.py [--model turbo|turbo_ru] [--variants fp16 int8 int4] [--runs 10]

1. PyTorch fp32 reference (CPU, HF weights, same split modules; validated against HF
   generate): encoder states + greedy tokens per clip -> .cache/ref_<model>.npz.
2. Each variant runs in a SUBPROCESS (`--worker`): CoreAIRuntime can abort the process
   (SIGTRAP) on bad inputs, so a crash is recorded instead of killing the whole run, and
   all inputs are validated against the function descriptors before every call.
   - encoder max |diff| vs torch, decoder argmax agreement (teacher-forced on torch tokens)
   - free-running greedy decoding (forced language, no timestamps) -> CER (ru) / WER (en)
   - timings (median of N): encoder (30 s window), cross_kv, per-token decode step,
     end-to-end (front-end + encoder + cross_kv + prompt + greedy) for a 3 s and a 12 s clip.
Test audio: Bench/data/tts/*.wav, refs from Bench/manifests/tts_smoke_{ru,en}.jsonl.
"""

import argparse
import asyncio
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from common import (
    CACHE, MAX_TARGET, OUT, ROOT, SAMPLE_RATE, STEMS, load_json, log_mel, prompt_ids,
)

BENCH = ROOT.parents[2] / "Bench"
MANIFESTS = {lang: BENCH / "manifests" / f"tts_smoke_{lang}.jsonl" for lang in ("ru", "en")}


# --------------------------------------------------------------------------- data
def load_clips() -> list[dict]:
    clips = []
    for lang, path in MANIFESTS.items():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                audio, sr = sf.read((path.parent / row["audio"]).resolve(), dtype="float32")
                assert sr == SAMPLE_RATE and audio.ndim == 1
                clips.append({"id": row["id"], "lang": lang, "ref": row["ref_text"], "audio": audio})
    return clips


def timing_clips(clips) -> dict:
    by_id = {c["id"]: c for c in clips}
    three = by_id["tts_en_04"]["audio"]  # 3.06 s
    twelve = np.concatenate([by_id["tts_ru_11"]["audio"], by_id["tts_ru_08"]["audio"]])
    twelve = np.pad(twelve, (0, 12 * SAMPLE_RATE - len(twelve)))
    return {"3s": (three, "en"), "12s": (twelve, "ru")}


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def error_rate(hyps, refs, words: bool) -> float:
    split = (lambda s: normalize(s).split()) if words else (lambda s: list(normalize(s)))
    return sum(edit_distance(split(h), split(r)) for h, r in zip(hyps, refs)) / sum(
        len(split(r)) for r in refs)


def scores(clips, hyps) -> dict:
    out = {}
    for lang, words in (("ru", False), ("en", True)):
        idx = [i for i, c in enumerate(clips) if c["lang"] == lang]
        out[f"{'WER' if words else 'CER'}_{lang}"] = error_rate(
            [hyps[i] for i in idx], [clips[i]["ref"] for i in idx], words)
    return out


# --------------------------------------------------------------------------- reference
def torch_reference(model_key: str, clips, fb) -> Path:
    import torch

    from common import CrossKV, Decoder, Encoder, load_hf

    path = CACHE / f"ref_{model_key}.npz"
    if path.exists():
        return path
    hf = load_hf(model_key)
    enc, ckv, dec = Encoder(hf), CrossKV(hf), Decoder(hf)
    ids = load_json(OUT / "special_tokens.json")
    data = {}
    with torch.inference_mode():
        for c in clips:
            x = torch.from_numpy(log_mel(c["audio"], fb))[None]
            h = enc(x)
            ck, cv = ckv(h)
            kc = torch.zeros(len(dec.layers), dec.h, MAX_TARGET, dec.dh)
            vc = torch.zeros_like(kc)
            toks = prompt_ids(ids, c["lang"])
            lg = dec(torch.tensor([toks], dtype=torch.int32),
                     torch.arange(len(toks), dtype=torch.int32)[None], ck, cv, kc, vc)
            while True:
                nxt = int(lg[0, -1].argmax())
                toks.append(nxt)
                if nxt == ids["eot"] or len(toks) >= MAX_TARGET:
                    break
                lg = dec(torch.tensor([[nxt]], dtype=torch.int32),
                         torch.tensor([[len(toks) - 1]], dtype=torch.int32), ck, cv, kc, vc)
            data[f"{c['id']}/enc"] = h[0].numpy().astype(np.float16)
            data[f"{c['id']}/tokens"] = np.array(toks, np.int32)
    np.savez(path, **data)
    return path


# --------------------------------------------------------------------------- Core AI worker
class Fn:
    """Core AI function wrapper that validates inputs against the descriptor first."""

    DT = {"float16": np.float16, "float32": np.float32, "int32": np.int32}

    def __init__(self, model, fn_name, label=None):
        self.f = model.load_function(fn_name)
        self.name = label or fn_name
        d = self.f.desc
        self.inputs = {n: self._spec(d.input_descriptor(n)) for n in d.input_names}
        self.states = {n: self._spec(d.state_descriptor(n)) for n in d.state_names}
        self.outputs = list(d.output_names)

    @staticmethod
    def _spec(desc):
        # str(desc) looks like "[1, -1], int32, bytes"; parse shape (-1 = dynamic) + dtype
        s = str(desc)
        shape = [int(v) for v in s[s.index("[") + 1: s.index("]")].split(",") if v.strip()]
        dtype = s.split("]")[1].split(",")[1].strip()
        return shape, dtype

    def _check(self, kind, name, arr, spec):
        shape, dtype = spec
        if arr.dtype != self.DT[dtype]:
            raise TypeError(f"{self.name}.{kind} {name}: dtype {arr.dtype} != {dtype}")
        if len(shape) != arr.ndim or any(s >= 0 and s != a for s, a in zip(shape, arr.shape)):
            raise ValueError(f"{self.name}.{kind} {name}: shape {arr.shape} vs {shape}")
        if not arr.flags["C_CONTIGUOUS"]:
            raise ValueError(f"{self.name}.{kind} {name}: not contiguous")

    def prepare(self, kind, name, arr):
        from coreai.runtime import NDArray

        arr = np.ascontiguousarray(arr)
        self._check(kind, name, arr, (self.inputs if kind == "input" else self.states)[name])
        return NDArray(arr)

    async def __call__(self, inputs: dict, state: dict | None = None):
        from coreai.runtime import NDArray

        if set(inputs) != set(self.inputs) or set(state or {}) != set(self.states):
            raise KeyError(f"{self.name}: inputs {sorted(inputs)} / state {sorted(state or {})}")
        ins = {k: v if isinstance(v, NDArray) else self.prepare("input", k, v)
               for k, v in inputs.items()}
        return await self.f(ins, state=state or {})


def log(msg: str) -> None:
    print(f"[worker] {msg}", file=sys.stderr, flush=True)


def spec_options(units: str):
    # GPU / ANE / default specializations deliberately not offered: they crashed
    # CoreAIRuntime (MPSGraph assertion / SIGSEGV) on this machine -- see RESULTS.md.
    from coreai.runtime import SpecializationOptions

    if units == "cpu":
        return SpecializationOptions.cpu_only()
    raise ValueError(f"{units}: only cpu_only is allowed (preferred-ANE falls back to the "
                     "GPU/MPSGraph path, which crashed the process)")


async def worker(model_key: str, variant: str, runs: int, result_path: Path,
                 units: str = "default") -> None:
    from coreai.runtime import AIModel

    clips = load_clips()
    fb = np.fromfile(OUT / "mel_filters.f32", dtype="<f4").reshape(128, 201)
    ids = load_json(OUT / "special_tokens.json")
    eot = ids["eot"]
    ref = np.load(CACHE / f"ref_{model_key}.npz")
    from transformers import WhisperTokenizerFast

    tok = WhisperTokenizerFast(tokenizer_file=str(OUT / "tokenizer.json"))

    # units "X" = all functions on X; "X/Y" = encoder+cross_kv on X, decoder on Y
    enc_u, dec_u = (units.split("/") + [units])[:2]
    t0 = time.perf_counter()
    fns = {}
    for name, u in (("encoder", enc_u), ("cross_kv", enc_u), ("decoder", dec_u)):
        path = OUT / f"{STEMS[model_key]}_{variant}_{name}.aimodel"
        log(f"loading {path.name} units={u}")
        model = await AIModel.load(str(path), specialization_options=spec_options(u))
        fns[name] = Fn(model, "main", name)
    enc_f, ckv_f, dec_f = fns["encoder"], fns["cross_kv"], fns["decoder"]
    res = {"variant": variant, "units": units, "load_s": time.perf_counter() - t0}
    log(f"loaded in {res['load_s']:.1f}s")
    k_shape = dec_f.inputs["k_cache"][0]

    class Cache:
        """Caller-owned explicit KV cache (numpy). NDArray(...) copies its source and
        NDArray.numpy() is a copy too, so the arrays are re-wrapped after every write
        (a Swift caller would write the rows straight into its NDArray buffers)."""

        def __init__(self):
            self.np = {n: np.zeros(k_shape, np.float16) for n in ("k_cache", "v_cache")}
            self.nd = {n: dec_f.prepare("input", n, a) for n, a in self.np.items()}

        def write(self, out, p):
            for n, o in (("k_cache", "new_k"), ("v_cache", "new_v")):
                self.np[n][:, :, p] = out[o].numpy()[:, :, 0]
                self.nd[n] = dec_f.prepare("input", n, self.np[n])

    def new_state():
        return Cache()

    async def encode(audio):
        feats = log_mel(audio, fb)[None].astype(np.float16)
        h = (await enc_f({"input_features": feats}))["encoder_hidden_states"]
        kv = await ckv_f({"encoder_hidden_states": h})
        return h, kv["cross_k"], kv["cross_v"]

    async def step(ck, cv, st, toks, start):
        # static decoder: one token per call (prompt = len(toks) calls)
        for i, t in enumerate(toks):
            out = await dec_f({
                "input_ids": np.array([[t]], np.int32),
                "position_ids": np.array([[start + i]], np.int32),
                "cross_k": ck, "cross_v": cv, **st.nd})
            st.write(out, start + i)
        return out["logits"].numpy()[0].astype(np.float32)  # [1, V]

    async def greedy(ck, cv, lang, step_times=None):
        st = new_state()
        toks = prompt_ids(ids, lang)
        lg = await step(ck, cv, st, toks, 0)
        while True:
            nxt = int(lg[-1].argmax())
            toks.append(nxt)
            if nxt == eot or len(toks) >= MAX_TARGET:
                return toks
            t1 = time.perf_counter()
            lg = await step(ck, cv, st, [nxt], len(toks) - 1)
            if step_times is not None:
                step_times.append(time.perf_counter() - t1)

    enc_diff, agree, total, hyps, per_clip = 0.0, 0, 0, [], []
    enc_rel, enc_mean, enc_cos = 0.0, 0.0, 1.0
    for c in clips:
        log(c["id"])
        h, ck, cv = await encode(c["audio"])
        he, hr = h.numpy()[0].astype(np.float32), ref[f"{c['id']}/enc"].astype(np.float32)
        enc_diff = max(enc_diff, float(np.abs(he - hr).max()))
        enc_rel = max(enc_rel, float(np.abs(he - hr).max() / np.abs(hr).max()))
        enc_mean = max(enc_mean, float(np.abs(he - hr).mean()))
        enc_cos = min(enc_cos, float((he * hr).sum() / np.linalg.norm(he) / np.linalg.norm(hr)))
        # teacher-forced argmax agreement on the torch token sequence (stepwise)
        rt = ref[f"{c['id']}/tokens"].tolist()
        st = new_state()
        lg = await step(ck, cv, st, rt[:4], 0)
        for p in range(4, len(rt)):
            agree += int(lg[-1].argmax() == rt[p])
            total += 1
            if p < len(rt) - 1:
                lg = await step(ck, cv, st, [rt[p]], p)
        toks = await greedy(ck, cv, c["lang"])
        hyp = tok.decode([t for t in toks if t < eot]).strip()
        ref_hyp = tok.decode([t for t in rt if t < eot]).strip()
        hyps.append(hyp)
        per_clip.append({"id": c["id"], "ref": c["ref"], "hyp": hyp, "torch_hyp": ref_hyp,
                         "same_as_torch": toks == rt})
    res.update(encoder_max_abs_diff=enc_diff, encoder_rel_max_diff=enc_rel,
               encoder_mean_abs_diff=enc_mean, encoder_min_cosine=enc_cos, argmax_agreement=agree / total,
               argmax_tokens=total, clips=per_clip, **scores(clips, hyps),
               identical_to_torch=sum(p["same_as_torch"] for p in per_clip))

    log("timings")
    # ---- timings
    feats = log_mel(timing_clips(clips)["3s"][0], fb)[None].astype(np.float16)
    feats_nd = enc_f.prepare("input", "input_features", feats)
    for _ in range(3):
        h = (await enc_f({"input_features": feats_nd}))["encoder_hidden_states"]
    t_enc, t_ckv = [], []
    for _ in range(runs):
        t1 = time.perf_counter()
        h = (await enc_f({"input_features": feats_nd}))["encoder_hidden_states"]
        t_enc.append(time.perf_counter() - t1)
        t1 = time.perf_counter()
        kv = await ckv_f({"encoder_hidden_states": h})
        t_ckv.append(time.perf_counter() - t1)
    res["encoder_ms"] = 1000 * statistics.median(t_enc)
    res["cross_kv_ms"] = 1000 * statistics.median(t_ckv)

    for name, (audio, lang) in timing_clips(clips).items():
        totals, steps, n_tok = [], [], 0
        for i in range(runs + 2):
            t1 = time.perf_counter()
            _, ck, cv = await encode(audio)
            st_times = []
            toks = await greedy(ck, cv, lang, st_times)
            if i >= 2:  # warm-up
                totals.append(time.perf_counter() - t1)
                steps += st_times
            n_tok = len(toks) - 4
        res[f"total_{name}_ms"] = 1000 * statistics.median(totals)
        res[f"tokens_{name}"] = n_tok
        res[f"step_{name}_ms"] = 1000 * statistics.median(steps) if steps else float("nan")
        res[f"text_{name}"] = tok.decode([t for t in toks if t < eot]).strip()
    res["decode_step_ms"] = res["step_12s_ms"]
    result_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------- driver
def report(res: dict, clips) -> None:
    v = res["variant"]
    print(f"\n=== {v} [{res['units']}] ===  (load {res['load_s']:.1f}s)")
    print(f"  encoder vs torch fp32: max |diff| = {res['encoder_max_abs_diff']:.4f} "
          f"(rel. to max|ref| {res['encoder_rel_max_diff']:.2e}), worst-clip mean |diff| = "
          f"{res['encoder_mean_abs_diff']:.2e}, min cosine = {res['encoder_min_cosine']:.6f}")
    print(f"  decoder argmax agreement (teacher-forced) = {res['argmax_agreement']:.2%} "
          f"over {res['argmax_tokens']} tokens; greedy identical to torch: "
          f"{res['identical_to_torch']}/{len(res['clips'])}")
    for p in res["clips"]:
        flag = "" if p["same_as_torch"] else f"   [torch: {p['torch_hyp']}]"
        print(f"  {p['id']}: {p['hyp']}{flag}")
    print(f"  CER ru = {res['CER_ru']:.2%}   WER en = {res['WER_en']:.2%}")
    print(f"  encoder (30 s window) {res['encoder_ms']:.1f} ms | cross_kv {res['cross_kv_ms']:.1f} ms"
          f" | decode step {res['decode_step_ms']:.2f} ms")
    for n in ("3s", "12s"):
        print(f"  total {n}: {res[f'total_{n}_ms']:.0f} ms ({res[f'tokens_{n}']} tokens, "
              f"step {res[f'step_{n}_ms']:.2f} ms)  '{res[f'text_{n}']}'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="turbo", choices=list(STEMS))
    ap.add_argument("--variants", nargs="+", default=["fp16", "int8", "int4"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--units", default="cpu", choices=["cpu"],
                    help="cpu_only; ANE/GPU/default specializations crashed CoreAIRuntime "
                         "(SIGTRAP/SIGSEGV in MPSGraph) on this machine -- see RESULTS.md")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    results = CACHE / "results"
    results.mkdir(parents=True, exist_ok=True)

    if args.worker:
        asyncio.run(worker(args.model, args.worker, args.runs,
                           results / f"{args.model}_{args.worker}_{args.units.replace('/', '-')}.json", args.units))
        return

    clips = load_clips()
    fb = np.fromfile(OUT / "mel_filters.f32", dtype="<f4").reshape(128, 201)
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3-turbo")
    fe_err = max(float(np.abs(log_mel(c["audio"], fb) - fe(
        c["audio"], sampling_rate=SAMPLE_RATE, return_tensors="np").input_features[0]).max())
        for c in clips)
    print(f"front-end: numpy (frontend.json + mel_filters.f32) vs HF extractor max |diff| = {fe_err:.2e}")

    ref = np.load(torch_reference(args.model, clips, fb))
    from transformers import WhisperTokenizerFast

    tok = WhisperTokenizerFast(tokenizer_file=str(OUT / "tokenizer.json"))
    eot = load_json(OUT / "special_tokens.json")["eot"]
    th = [tok.decode([t for t in ref[f"{c['id']}/tokens"] if t < eot]).strip() for c in clips]
    print(f"\n=== PyTorch fp32 reference ({args.model}) ===")
    for c, h in zip(clips, th):
        print(f"  {c['id']}: REF {c['ref']}\n  {'':{len(c['id'])}}  HYP {h}")
    print("  " + "   ".join(f"{k} = {v:.2%}" for k, v in scores(clips, th).items()))

    for v in args.variants:
        out = results / f"{args.model}_{v}_{args.units.replace('/', '-')}.json"
        out.unlink(missing_ok=True)
        p = subprocess.run([sys.executable, __file__, "--model", args.model, "--worker", v,
                            "--runs", str(args.runs), "--units", args.units],
                           capture_output=True, text=True)
        if p.returncode != 0 or not out.exists():
            lines = (p.stderr or "").splitlines()
            (CACHE / "logs").mkdir(exist_ok=True)
            (CACHE / "logs" / f"worker_{args.model}_{v}_{args.units.replace('/', '-')}.log").write_text(p.stderr or "")
            stage = [l for l in lines if l.startswith("[worker]")][-1:]
            err = "\n".join(stage + [l[:300] for l in lines if "rror" in l][-4:])
            print(f"\n=== {v} === WORKER FAILED (exit {p.returncode}):\n{err}")
            continue
        report(json.loads(out.read_text()), clips)


if __name__ == "__main__":
    main()
