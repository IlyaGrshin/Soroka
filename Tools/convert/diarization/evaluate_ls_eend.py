"""Evaluate LS-EEND: original PyTorch step (fp32) vs Core AI fp16/int8 step models (CPU).

    uv run evaluate_ls_eend.py [--names ...] [--models ls_eend_dih3_step_fp16 ...]

Every run is an isolated subprocess (Core AI can abort the process). Writes
out/ls_eend/results.json with DER (collar 0 / 0.25, median filter 11), parity of the
speaker-activity probabilities vs PyTorch, and per-step latency.
"""

import argparse
import json

import numpy as np

from common import CACHE, OUT, TEST_FILES, TESTDATA, der
from coreai_rt import run_isolated

LDIR = OUT / "ls_eend"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=TEST_FILES)
    ap.add_argument("--models", nargs="+", default=["ls_eend_dih3_step_fp16", "ls_eend_dih3_step_int8"])
    args = ap.parse_args()
    path = LDIR / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in args.names:
        entry = results.setdefault(name, {})
        ref = TESTDATA / f"{name}.rttm"
        runs = [("torch_dih3", ["ls_eend_stream.py", "--name", name, "--torch"])]
        runs += [(f"coreai_{m}_cpu", ["ls_eend_stream.py", "--name", name, "--model", m, "--unit", "cpu"])
                 for m in args.models]
        for tag, cmd in runs:
            r = run_isolated(cmd, log=CACHE / "logs" / f"ls_{name}_{tag}.log", timeout=7200)
            if not r["ok"]:
                entry[tag] = {"error": f"returncode {r['returncode']}", "tail": r["tail"]}
                print(f"{name} {tag}: FAILED rc={r['returncode']}\n{r['tail']}")
                continue
            hyp = OUT.parent / r["result"]["rttm"]
            e = {"der": der(ref, hyp), "der_collar025": der(ref, hyp, 0.25), "run": r["result"]}
            if tag != "torch_dih3":
                p0 = np.load(CACHE / "ls_eend" / f"{name}.torch_dih3.probs.npy")
                p1 = np.load(CACHE / "ls_eend" / f"{name}.{tag}.probs.npy")
                e["probs_max_abs_diff_vs_torch"] = float(np.abs(p0 - p1).max())
                e["activity_agreement_vs_torch"] = float(((p0 > 0.5) == (p1 > 0.5)).mean())
                e["der_vs_torch"] = der(LDIR / "rttm" / f"{name}.torch_dih3.rttm", hyp)
            entry[tag] = e
            print(f"{name} {tag}: DER {e['der']['DER']:.2%} (collar .25: {e['der_collar025']['DER']:.2%}) "
                  f"step {r['result']['step_ms']['median']:.2f}/{r['result']['step_ms']['p95']:.2f} ms "
                  f"RTFx {r['result']['rtfx']:.1f}"
                  + (f" | vs torch: maxdiff {e['probs_max_abs_diff_vs_torch']:.3f}, "
                     f"agree {e['activity_agreement_vs_torch']:.4f}" if tag != "torch_dih3" else ""))
            path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
