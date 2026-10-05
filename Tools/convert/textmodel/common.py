import os, json, re, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / ".hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16


def load_lm(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE)
    except Exception as e:  # multimodal checkpoints (Qwen3.5)
        print("CausalLM load failed:", repr(e)[:300])
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=DTYPE)
    model.to(DEVICE).eval()
    return tok, model


def chat_ids(tok, msgs):
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if "<think>" not in text.split("<|im_start|>assistant")[-1] and "qwen3" in str(type(tok)).lower():
        pass
    return text, tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)


@torch.inference_mode()
def generate(tok, model, msgs, max_new_tokens):
    text, ids = chat_ids(tok, msgs)
    if DEVICE == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if DEVICE == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    new = out[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), int(ids.shape[1]), int(len(new)), dt, text
