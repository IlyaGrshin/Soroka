"""Gold reference for nvidia/parakeet-unified-en-0.6b from NeMo itself (offline + buffered streaming).

Runs in a separate venv (NeMo 3.0 is heavy and pins its own torch):
    uv venv -p 3.12 .cache/nemo-venv && VIRTUAL_ENV=.cache/nemo-venv uv pip install "nemo_toolkit[asr]==3.0.0"
    .cache/nemo-venv/bin/python nemo_ref.py <wav>...

Writes .cache/nemo_ref_unified.npz/.json: per wav the NeMo features, projected encoder output
(joint.enc applied), offline greedy ids/text, and streaming ids/text per context
(the loop of examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py,
att_context_size_as_chunk=true, greedy_batch label-looping decoding).
"""

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
CONTEXTS = {"560ms": (70, 2, 5), "160ms": (70, 1, 1), "1120ms": (70, 7, 7)}


def main():
    from nemo.collections.asr.models import ASRModel
    from nemo.collections.asr.parts.utils.rnnt_utils import batched_hyps_to_hypotheses
    from nemo.collections.asr.parts.utils.streaming_utils import ContextSize, StreamingBatchedAudioBuffer

    nemo = next((CACHE / "hf").rglob("parakeet-unified-en-0.6b.nemo"))
    model = ASRModel.restore_from(str(nemo), map_location="cpu").eval()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    computer = model.decoding.decoding.decoding_computer
    F = 1280

    arrays, meta = {}, {}
    for wav in sys.argv[1:]:
        name = Path(wav).stem
        audio, _ = librosa.load(wav, sr=16000)
        sig = torch.tensor(audio)[None]
        n = torch.tensor([sig.shape[1]])
        with torch.inference_mode():
            model.encoder.set_default_att_context_size([-1, -1, -1])
            feats, flen = model.preprocessor(input_signal=sig, length=n)
            enc, elen = model.encoder(audio_signal=feats, length=flen)
            proj = model.joint.enc(enc.transpose(1, 2))[0]  # [T', 640]
            hyps, _ = computer(x=enc.transpose(1, 2), out_len=elen)
            off_ids = batched_hyps_to_hypotheses(hyps, batch_size=1)[0].y_sequence.tolist()
        arrays[f"{name}/features"] = feats[0, :, : int(flen)].numpy()
        arrays[f"{name}/encoded"] = proj.numpy()
        entry = {"offline_ids": off_ids, "offline_text": model.tokenizer.ids_to_text(off_ids)}

        for cname, (L, C, R) in CONTEXTS.items():
            ctx = ContextSize(left=L * F, chunk=C * F, right=R * F)
            with torch.inference_mode():
                model.encoder.set_default_att_context_size([L, C, R])
                buf = StreamingBatchedAudioBuffer(batch_size=1, context_samples=ctx, dtype=sig.dtype, device="cpu")
                left_s, right_s, total = 0, min((C + R) * F, sig.shape[1]), sig.shape[1]
                rest = n.clone()
                state, cur = None, None
                while left_s < total:
                    clen = min(right_s, total) - left_s
                    last_b = torch.tensor([clen >= int(rest)])
                    last = right_s >= total
                    lens = torch.where(last_b, rest, torch.full_like(rest, clen))
                    buf.add_audio_batch_(sig[:, left_s:right_s], audio_lengths=lens, is_last_chunk=last,
                                         is_last_chunk_batch=last_b)
                    eo, el = model(input_signal=buf.samples, input_signal_length=buf.context_size_batch.total())
                    eo = eo.transpose(1, 2)
                    ec = buf.context_size.subsample(factor=F)
                    ecb = buf.context_size_batch.subsample(factor=F)
                    eo = eo[:, ec.left:]
                    dl = torch.where(last_b, el - ecb.left, ecb.chunk)
                    h, state = computer(x=eo, out_len=dl, prev_batched_state=state)
                    if cur is None:
                        cur = h
                    else:
                        cur.merge_(h)
                    rest -= lens
                    left_s = right_s
                    right_s = min(right_s + C * F, total)
                ids = batched_hyps_to_hypotheses(cur, batch_size=1)[0].y_sequence.tolist()
            entry[f"stream_{cname}_ids"] = ids
            entry[f"stream_{cname}_text"] = model.tokenizer.ids_to_text(ids)
        meta[name] = entry
        print(name, "|", entry["offline_text"], "|", entry["stream_560ms_text"], flush=True)
    np.savez(CACHE / "nemo_ref_unified.npz", **arrays)
    (CACHE / "nemo_ref_unified.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
