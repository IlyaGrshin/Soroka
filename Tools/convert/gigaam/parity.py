"""Parity, end-to-end CER and latency of the exported .aimodel variants vs PyTorch.

    uv run gigaam/parity.py [--variants fp16 int8 int4 pal4 fp16_ane] [--runs 20]

Audio is synthesized with macOS `say -v Milena` into .cache/tts/.
PyTorch reference = original checkpoint pipeline (torchaudio front-end, fp32, CPU).
Core AI path = numpy front-end built from out/window.f32 + out/mel_filters.f32 (what the
Swift app reproduces) -> .aimodel -> greedy CTC with out/vocab.json.

Every Core AI variant runs in its own subprocess (`--worker <variant>`), so a runtime
abort (e.g. a Swift assertion -> SIGTRAP) is recorded as a failure instead of killing
the whole run. Inference calls are strictly sequential.
"""

import argparse
import asyncio
import pickle
import re
import statistics
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from common import (
    ANE_BUCKETS_S, CACHE, MODEL_STEM, N_MELS, OUT, SAMPLE_RATE, VARIANTS, bucket_frames,
    ctc_greedy, encoder_frames, load_frontend_arrays, load_vocab, log_mel,
)

MIN_FRAMES, MAX_FRAMES = 16, 4000  # dynamic-shape bounds baked into export.py
TIMING_CLIPS_S = (5, 15)
UNIT_OPTIONS = ("default", "cpu_only", "pref_neural_engine", "pref_gpu")

# (text spoken by TTS, expected written-form transcript). The e2e model normalizes
# numbers/units, so references use the written form it is trained to emit.
SENTENCES = [
    ("Привет! Как у тебя дела сегодня?", "Привет! Как у тебя дела сегодня?"),
    ("Встреча перенесена на 15 марта 2025 года, в 14:30.",
     "Встреча перенесена на 15 марта 2025 года, в 14:30."),
    ("Пожалуйста, купи молоко, хлеб, яйца и два килограмма яблок.",
     "Пожалуйста, купи молоко, хлеб, яйца и 2 кг яблок."),
    ("Температура воздуха опустилась до минус 12 градусов.",
     "Температура воздуха опустилась до -12°."),
    ("Сколько стоит билет до Санкт-Петербурга? Около 3500 рублей.",
     "Сколько стоит билет до Санкт-Петербурга? Около 3500 рублей."),
    ("Мы обсудили бюджет проекта, сроки и риски, а затем приняли решение.",
     "Мы обсудили бюджет проекта, сроки и риски, а затем приняли решение."),
    ("Позвони мне завтра утром, если сможешь.", "Позвони мне завтра утром, если сможешь."),
    ("В 2024 году компания выросла на 37 процентов.", "В 2024 году компания выросла на 37%."),
    ("Искусственный интеллект меняет то, как мы работаем и учимся.",
     "Искусственный интеллект меняет то, как мы работаем и учимся."),
    ("Нет, я не согласен с этим предложением: оно слишком дорогое.",
     "Нет, я не согласен с этим предложением: оно слишком дорогое."),
]
REFS = [ref for _, ref in SENTENCES]

TTS = CACHE / "tts"
WORK = CACHE / "parity"


def synthesize(i: int, text: str) -> np.ndarray:
    TTS.mkdir(parents=True, exist_ok=True)
    aiff, wav = TTS / f"s{i:02d}.aiff", TTS / f"s{i:02d}.wav"
    if not wav.exists():
        subprocess.run(["say", "-v", "Milena", "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                        str(aiff), str(wav)], check=True)
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == SAMPLE_RATE
    return audio


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)  # "3 500" -> "3500"
    return " ".join(text.split())


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyps: list[str], refs: list[str]) -> float:
    errs = sum(edit_distance(normalize(h), normalize(r)) for h, r in zip(hyps, refs))
    return errs / sum(len(normalize(r)) for r in refs)


# ------------------------------------------------------------- Core AI worker ----

def unit_options(name: str):
    from coreai.runtime import ComputeUnitKind, SpecializationOptions
    if name == "default":
        return None
    if not SpecializationOptions.is_supported():
        raise RuntimeError("specialization options unsupported on this runtime")
    return {
        "cpu_only": SpecializationOptions.cpu_only,
        "pref_neural_engine": lambda: SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine()),
        "pref_gpu": lambda: SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.gpu()),
    }[name]()


class Runner:
    """Wraps one loaded asset. Validates inputs before every call; for the static
    `fp16_ane` asset, zero-pads audio to the smallest bucket. Returns (log-probs for all
    output frames, number of frames covering the real audio). Decode ALL frames: the
    model often emits the final punctuation mark a few frames after speech ends."""

    def __init__(self, model, static: bool):
        self.static = static
        names = model.function_names
        self.fns = {n: model.load_function(n) for n in names} if static else {
            "main": model.load_function("main")}

    async def __call__(self, audio: np.ndarray, window, fb) -> np.ndarray:
        from coreai.runtime import NDArray
        n_real = encoder_frames(1 + (len(audio) - 320) // 160)
        if self.static:
            secs = next(s for s in ANE_BUCKETS_S if len(audio) <= s * SAMPLE_RATE)
            audio = np.pad(audio, (0, secs * SAMPLE_RATE - len(audio)))
            fn = self.fns[f"main_s{secs}"]
        else:
            fn = self.fns["main"]
        feats = log_mel(audio, window, fb)
        frames = feats.shape[1]
        if self.static:
            assert frames == bucket_frames(secs), (frames, secs)
        else:
            assert MIN_FRAMES <= frames <= MAX_FRAMES, f"{frames} frames outside export bounds"
        x = np.ascontiguousarray(feats[None], dtype=np.float16)
        assert x.shape == (1, N_MELS, frames) and x.dtype == np.float16
        out = (await fn({"features": NDArray(x)}))["logits"].numpy()
        assert out.shape == (1, encoder_frames(frames), 257), out.shape
        return out[0].astype(np.float32), n_real


async def worker(variant: str, runs: int) -> dict:
    from coreai.runtime import AIModel
    ref = pickle.loads((WORK / "ref.pkl").read_bytes())
    window, fb = load_frontend_arrays()
    vocab = load_vocab()
    static = variant == "fp16_ane"
    path = OUT / f"{MODEL_STEM}_{variant}.aimodel"
    res = {"variant": variant, "timing": {}}

    # Accuracy pass. The static asset only runs on the ANE when asked to (see RESULTS.md).
    t0 = time.perf_counter()
    acc_opts = "pref_neural_engine" if static else "default"
    runner = Runner(await AIModel.load(str(path), specialization_options=unit_options(acc_opts))
                    if acc_opts != "default" else await AIModel.load(str(path)), static)
    res["load_s"], res["acc_options"] = time.perf_counter() - t0, acc_opts
    max_diff, top1_diff, agree, frames, hyps = 0.0, 0.0, 0, 0, []
    for audio, ref_lp in zip(ref["audios"], ref["logits"]):
        full, n_real = await runner(audio, window, fb)
        out = full[:n_real]
        max_diff = max(max_diff, float(np.abs(out - ref_lp).max()))
        top1_diff = max(top1_diff, float(np.abs(out.max(-1) - ref_lp.max(-1)).max()))
        agree += int((out.argmax(-1) == ref_lp.argmax(-1)).sum())
        frames += len(ref_lp)
        hyps.append(ctc_greedy(full, vocab))
    res |= {"max_diff": max_diff, "top1_diff": top1_diff, "agree": agree / frames,
            "frames": frames, "hyps": hyps}

    for name in UNIT_OPTIONS:
        try:
            t0 = time.perf_counter()
            opts = unit_options(name)
            model = await (AIModel.load(str(path)) if opts is None
                           else AIModel.load(str(path), specialization_options=opts))
            r = Runner(model, static)
            load_s = time.perf_counter() - t0
            cell = {"load_s": load_s}
            for secs in TIMING_CLIPS_S:
                clip = ref["long_audio"][: secs * SAMPLE_RATE]
                for _ in range(3):
                    await r(clip, window, fb)
                # Includes the numpy front-end (its cost is printed separately).
                ts = []
                for _ in range(runs):
                    t = time.perf_counter()
                    await r(clip, window, fb)
                    ts.append(time.perf_counter() - t)
                cell[secs] = statistics.median(ts)
            res["timing"][name] = cell
        except Exception as e:  # noqa: BLE001 - record and keep going
            res["timing"][name] = {"error": f"{type(e).__name__}: {str(e)[-160:]}"}
    return res


# ---------------------------------------------------------------- reference ----

def reference(runs: int) -> dict:
    import torch
    from common import EncoderCTC, load_asr, torch_log_mel

    asr, _ = load_asr()
    module = EncoderCTC(asr).eval()
    window, fb = load_frontend_arrays()
    audios = [synthesize(i, spoken) for i, (spoken, _) in enumerate(SENTENCES)]
    fe_err = max(np.abs(log_mel(a, window, fb) - torch_log_mel(asr, a)).max() for a in audios)
    hyps, logits = [], []
    with torch.inference_mode():
        for a in audios:
            wav = torch.from_numpy(a)[None]
            enc, enc_len = asr(wav, torch.tensor([wav.shape[-1]]))
            hyps.append(asr.decoding.decode(asr.head, enc, enc_len)[0])
            logits.append(module(torch.from_numpy(log_mel(a, window, fb))[None])[0].numpy())
        long_audio = np.concatenate(audios * 3)
        timing = {}
        for secs in TIMING_CLIPS_S:
            x = torch.from_numpy(log_mel(long_audio[: secs * SAMPLE_RATE], window, fb))[None]
            for _ in range(2):
                module(x)
            ts = []
            for _ in range(min(runs, 10)):
                t = time.perf_counter()
                module(x)
                ts.append(time.perf_counter() - t)
            timing[secs] = statistics.median(ts)
    fe_t = []
    for _ in range(runs):
        t = time.perf_counter()
        log_mel(long_audio[: 15 * SAMPLE_RATE], window, fb)
        fe_t.append(time.perf_counter() - t)
    return {"audios": audios, "hyps": hyps, "logits": logits, "long_audio": long_audio,
            "fe_err": fe_err, "timing": timing, "fe_15s": statistics.median(fe_t)}


def fmt_timing(t: dict) -> str:
    if "error" in t:
        return "FAILED " + t["error"]
    cells = [f"{s}s {t[s] * 1000:6.1f} ms (RTFx {s / t[s]:4.0f})" for s in TIMING_CLIPS_S]
    return " | ".join(cells) + f" | load {t['load_s']:.1f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        res = asyncio.run(worker(args.worker, args.runs))
        (WORK / f"{args.worker}.pkl").write_bytes(pickle.dumps(res))
        return

    WORK.mkdir(parents=True, exist_ok=True)
    ref = reference(args.runs)
    (WORK / "ref.pkl").write_bytes(pickle.dumps(ref))
    print(f"front-end: numpy vs torchaudio max |diff| = {ref['fe_err']:.2e}; "
          f"numpy log-mel of 15 s takes {ref['fe_15s'] * 1000:.1f} ms (included in timings below)")
    print("\n=== PyTorch fp32 (CPU, eager) ===")
    for r, h in zip(REFS, ref["hyps"]):
        print(f"  REF: {r}\n  HYP: {h}")
    print(f"  CER vs reference = {cer(ref['hyps'], REFS):.2%}")
    print("  " + " | ".join(f"{s}s {t * 1000:6.1f} ms (RTFx {s / t:4.0f})"
                            for s, t in ref["timing"].items()))

    for variant in args.variants:
        path = OUT / f"{MODEL_STEM}_{variant}.aimodel"
        print(f"\n=== {path.name} ===", flush=True)
        (WORK / f"{variant}.pkl").unlink(missing_ok=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", variant,
                               "--runs", str(args.runs)], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  WORKER FAILED (exit {proc.returncode}); stderr tail:\n"
                  + "\n".join(proc.stderr.strip().splitlines()[-8:]))
            continue
        res = pickle.loads((WORK / f"{variant}.pkl").read_bytes())
        print(f"  load ({res['acc_options']}): {res['load_s']:.1f}s")
        print(f"  logits max |diff| vs torch = {res['max_diff']:.4f} (all 257 classes), "
              f"{res['top1_diff']:.4f} (per-frame max log-prob); "
              f"argmax agreement = {res['agree']:.2%} ({res['frames']} frames)")
        for h, th in zip(res["hyps"], ref["hyps"]):
            print(f"  HYP: {h}" + ("" if h == th else "   [differs from torch]"))
        same = sum(h == t for h, t in zip(res["hyps"], ref["hyps"]))
        print(f"  CER vs reference = {cer(res['hyps'], REFS):.2%}; "
              f"CER vs torch hyps = {cer(res['hyps'], ref['hyps']):.2%}; "
              f"identical to torch: {same}/{len(REFS)}")
        for name, t in res["timing"].items():
            print(f"  [{name:>18}] {fmt_timing(t)}")


if __name__ == "__main__":
    main()
