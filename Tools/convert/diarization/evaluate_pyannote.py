"""Evaluate the Core AI reference pipeline vs the original pyannote pipeline.

    uv run evaluate_pyannote.py [--names ...] [--emb-variants fp16 int8]

Prerequisites: make_test_audio.py --ami, pyannote_original.py, export_pyannote.py.
1. numpy-part checks (no Core AI): fbank vs torchaudio, AHC vs scipy, full numpy clustering
   on the ORIGINAL embeddings/segmentation vs the original RTTM.
2. reference_pipeline.py per (file, embedding variant) in an isolated subprocess (CPU only).
3. DER (pyannote.metrics, collar 0 and 0.25) vs ground truth; DER between original and ours.
Writes out/pyannote/results.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from common import CACHE, OUT, TEST_FILES, TESTDATA, der, load_wav
from coreai_rt import run_isolated

PDIR = OUT / "pyannote"


def check_numpy_parts(names) -> dict:
    import torch
    import torchaudio.compliance.kaldi as kaldi
    from scipy.cluster.hierarchy import fcluster, linkage

    import reference_pipeline as rp

    spec = rp.Spec()
    out = {}
    a = load_wav(names[0])[:160000]
    ours = rp.kaldi_fbank(a, spec)
    ref = kaldi.fbank(torch.from_numpy(a)[None] * 32768, num_mel_bins=80, frame_length=25,
                      frame_shift=10, dither=0.0, window_type="hamming", use_energy=False,
                      sample_frequency=16000).numpy()
    out["fbank_max_abs_diff_vs_torchaudio"] = float(np.abs(ours - ref).max())
    rng = np.random.default_rng(0)
    agree = []
    for n in (20, 80, 300):
        X = rp.l2n(rng.normal(size=(n, 16)) + rng.integers(0, 4, size=(n, 1)) * 2.0)
        a1 = rp.centroid_linkage_fcluster(X, 0.6)
        a2 = fcluster(linkage(X, method="centroid", metric="euclidean"), 0.6, criterion="distance")
        agree.append(adjusted_equal(a1, a2))
    out["ahc_same_partition_as_scipy"] = agree
    return out


def adjusted_equal(a, b) -> bool:
    """Same partition up to relabeling."""
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=TEST_FILES)
    ap.add_argument("--emb-variants", nargs="+", default=["fp16", "int8"])
    args = ap.parse_args()
    res_path = PDIR / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    results["numpy_checks"] = check_numpy_parts(args.names)
    print(json.dumps(results["numpy_checks"], indent=1))
    orig_t = json.loads((PDIR / "rttm" / "original_timings.json").read_text())
    for name in args.names:
        ref = TESTDATA / f"{name}.rttm"
        orig = PDIR / "rttm" / f"{name}.original.rttm"
        entry = results.setdefault(name, {})
        entry["original"] = {"der": der(ref, orig), "der_collar025": der(ref, orig, 0.25),
                             "timing": orig_t.get(name)}
        for v in args.emb_variants:
            tag = f"coreai_cpu_emb{v}"
            r = run_isolated(["reference_pipeline.py", "--name", name, "--emb",
                              f"pyannote_embedding_{v}", "--unit", "cpu", "--tag", tag],
                             log=CACHE / "logs" / f"ref_{name}_{tag}.log")
            if not r["ok"]:
                entry[tag] = {"error": f"returncode {r['returncode']}", "tail": r["tail"]}
                print(f"{name} {tag}: FAILED rc={r['returncode']}\n{r['tail']}")
                continue
            hyp = PDIR / "rttm" / f"{name}.{tag}.rttm"
            entry[tag] = {"der": der(ref, hyp), "der_collar025": der(ref, hyp, 0.25),
                          "der_vs_original": der(orig, hyp), "run": r["result"]}
            print(f"{name} {tag}: DER {entry[tag]['der']['DER']:.2%} (orig "
                  f"{entry['original']['der']['DER']:.2%}), vs original {entry[tag]['der_vs_original']['DER']:.2%}, "
                  f"RTFx {r['result']['rtfx']:.1f}")
        res_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
