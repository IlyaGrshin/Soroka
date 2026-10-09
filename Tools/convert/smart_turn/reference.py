"""Reference side (its own onnxruntime venv, not the coreml/ one):

    uv venv .venv-ref && uv pip install --python .venv-ref onnx onnxruntime numpy transformers==4.57.3 soundfile huggingface_hub
    .venv-ref/bin/python reference.py

1. Downloads Smart Turn v3.2 ONNX (fp32 `-gpu`, int8 `-cpu`) from pipecat-ai/smart-turn-v3.
2. Dumps fp32 initializers → out/weights_fp32.npz, mel filters → out/mel_filters.f32.
3. Runs the upstream inference path (`inference.py`: last 8 s, zero-pad at start,
   WhisperFeatureExtractor(chunk_length=8, do_normalize=True), ORT) on test clips →
   out/reference.npz (features + probabilities of both ONNX models), and checks the numpy
   front end in common.py against WhisperFeatureExtractor.
"""

import json

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnx import numpy_helper
from transformers import WhisperFeatureExtractor

from common import FRAMES, N_MELS, ONNX_FP32, ONNX_INT8, OUT, REPO, WINDOW, last_window, log_mel, test_clips


def session(path):
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {name: hf_hub_download(REPO, name, local_dir=OUT) for name in (ONNX_FP32, ONNX_INT8, "README.md")}

    model = onnx.load(paths[ONNX_FP32])
    weights = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    np.savez(OUT / "weights_fp32.npz", **weights)
    print(f"{len(weights)} initializers, {sum(w.size for w in weights.values()) / 1e6:.2f} M values")
    print("inputs:", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
    print("outputs:", [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])
    (OUT / "initializers.json").write_text(json.dumps({k: list(v.shape) for k, v in weights.items()}, indent=1))

    fe = WhisperFeatureExtractor(chunk_length=8)
    filters = fe.mel_filters.T.astype(np.float32)  # [80, 201]
    assert filters.shape == (N_MELS, 201)
    filters.tofile(OUT / "mel_filters.f32")

    sessions = {"fp32": session(paths[ONNX_FP32]), "int8": session(paths[ONNX_INT8])}
    ref = {}
    max_fe_diff = 0.0
    for name, audio in test_clips().items():
        x = last_window(audio)
        feats = fe(x, sampling_rate=16000, return_tensors="np", padding="max_length", max_length=WINDOW,
                   truncation=True, do_normalize=True).input_features.astype(np.float32)
        assert feats.shape == (1, N_MELS, FRAMES), feats.shape
        mine = log_mel(audio, filters)
        max_fe_diff = max(max_fe_diff, float(np.abs(mine - feats[0]).max()))
        ref[f"{name}/features"] = feats[0]
        for key, s in sessions.items():
            ref[f"{name}/p_{key}"] = np.float32(s.run(None, {"input_features": feats})[0].reshape(-1)[0])
        print(f"{name:24s} p_fp32={ref[f'{name}/p_fp32']:.4f}  p_int8={ref[f'{name}/p_int8']:.4f}")
    np.savez(OUT / "reference.npz", **ref)
    print(f"numpy front end vs WhisperFeatureExtractor: max |diff| = {max_fe_diff:.2e}")


if __name__ == "__main__":
    main()
