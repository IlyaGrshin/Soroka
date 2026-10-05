"""Validate the pure-PyTorch re-implementation against upstream references (fp32, CPU).

    uv run ref_check.py ultra      # vs transformers ParakeetForTDT on moondream/parakeet-ultra weights
    uv run ref_check.py v3         # vs transformers ParakeetForTDT on nvidia/parakeet-tdt-0.6b-v3
                                   #   (same arch; our loader on the nvidia weights)
Unified is checked against NeMo itself by nemo_ref.py (separate venv).

Checks: numpy front-end vs transformers ParakeetFeatureExtractor; projected encoder output;
greedy transcripts (ours vs HF generate()).
"""

import sys
from dataclasses import replace

import numpy as np
import soundfile as sf
import torch

from common import SPECS, build_vocab, detokenize, frontend_arrays, greedy_decode, load_model, log_mel, ROOT

WAVS = sorted((ROOT.parents[2] / "Bench" / "data" / "tts").glob("*.wav"))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "ultra"
    spec = SPECS["ultra"]
    if which == "v3":
        spec = replace(spec, repo="nvidia/parakeet-tdt-0.6b-v3", key="v3")
    import transformers
    ref = transformers.ParakeetForTDT.from_pretrained(spec.repo, dtype=torch.float32).eval()
    fe = transformers.ParakeetFeatureExtractor.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    ref.generation_config = transformers.GenerationConfig.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    ours = load_model(spec)
    vocab = build_vocab(spec)
    win, fb = frontend_arrays(spec)
    print("blank embedding row max |x| =", float(ours.decoder.embedding.weight[spec.cfg.blank_id].abs().max()))

    def dec_step(tok, h, c):
        with torch.no_grad():
            o, h2, c2 = ours.decoder.step(torch.tensor([[tok]]), torch.from_numpy(h), torch.from_numpy(c))
            return ours.decoder_projector(o)[0].numpy(), h2.numpy(), c2.numpy()

    def joint(e, d):
        with torch.no_grad():
            return ours.joint(torch.from_numpy(e), torch.from_numpy(d)).numpy()

    for wav in WAVS:
        audio, sr = sf.read(wav, dtype="float32")
        feats = log_mel(audio, win, fb)
        inp = fe(audio, sampling_rate=16000, return_tensors="pt")
        hf_feats = inp.input_features[0].T.numpy()[:, : feats.shape[1]]
        fe_diff = float(np.abs(hf_feats - feats).max())
        with torch.no_grad():
            enc_ours = ours.encoder_projector(ours.encoder(torch.from_numpy(feats)[None]))[0]
            enc_ref = ref.get_audio_features(input_features=inp.input_features,
                                             attention_mask=inp.attention_mask).pooler_output[0]
            enc_ref = enc_ref[: enc_ours.shape[0]]
            gen = ref.generate(**inp)
        enc_diff = float((enc_ours - enc_ref).abs().max())
        rel = enc_diff / float(enc_ref.abs().max())
        ids, _ = greedy_decode(enc_ours.numpy(), dec_step, joint, spec.cfg.blank_id, spec.cfg.durations)
        hyp = detokenize(ids, vocab)
        ref_ids = [int(i) for i in gen.sequences[0] if int(i) < spec.cfg.blank_id]
        ref_txt = detokenize(ref_ids, vocab)
        print(f"{wav.name}: fe|d|={fe_diff:.1e} enc|d|={enc_diff:.2e} (rel {rel:.1e}) T'={enc_ours.shape[0]}/{enc_ref.shape[0]}"
              f" same_ids={ids == ref_ids}\n   ours: {hyp}\n   hf  : {ref_txt}")


if __name__ == "__main__":
    main()
