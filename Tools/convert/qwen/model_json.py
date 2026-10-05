"""Write out/model.json: the I/O contract for the Swift runner.   uv run model_json.py [--variant int8]"""

import argparse
import json

from common import CTX, OUT, PREFILL_BUCKETS, REPO_ID, REVISION, STEM, VERIFY_N, cache_shapes, text_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="int8")
    args = ap.parse_args()
    c = text_config()
    sh = cache_shapes(c)
    vm = json.loads((OUT / "vocab_map.json").read_text())
    V = vm["new_vocab"]
    sp = vm["special"]
    fns = {"decode": (1, "all"), "verify": (VERIFY_N, "all"),
           **{f"prefill_{n}": (n, "last_valid") for n in PREFILL_BUCKETS}}
    functions = {}
    for name, (n, lg) in fns.items():
        functions[name] = {
            "N": n,
            "padding_allowed": name.startswith("prefill"),
            "inputs": {
                "input_ids": {"shape": [1, n], "dtype": "int32", "doc": "new token ids (trimmed vocab); padding = 0"},
                "position_ids": {"shape": [1, n], "dtype": "int32",
                                 "doc": "absolute positions p0..p0+n-1 of the valid tokens, then -1 for padding. "
                                        "p0 = number of tokens already in the cache. Valid tokens first."},
                "k_cache": {"shape": list(sh["k_cache"]), "dtype": "float16"},
                "v_cache": {"shape": list(sh["v_cache"]), "dtype": "float16"},
                "conv_state": {"shape": list(sh["conv_state"]), "dtype": "float16"},
                "rec_state": {"shape": list(sh["rec_state"]), "dtype": "float16"},
            },
            "outputs": {
                "logits": {"shape": [1, n if lg == "all" else 1, V], "dtype": "float16",
                           "doc": "all positions" if lg == "all" else "last VALID token only"},
                "new_k": {"shape": [sh["k_cache"][0], sh["k_cache"][1], n, sh["k_cache"][3]], "dtype": "float16"},
                "new_v": {"shape": [sh["v_cache"][0], sh["v_cache"][1], n, sh["v_cache"][3]], "dtype": "float16"},
                "new_conv_state": {"shape": list(sh["conv_state"]), "dtype": "float16"},
                "new_rec_state": {"shape": list(sh["rec_state"]), "dtype": "float16"},
            },
        }
    doc = {
        "asset": f"{STEM}_{args.variant}.aimodel",
        "source": {"repo": REPO_ID, "revision": REVISION, "license": "Apache-2.0"},
        "architecture": "Qwen3.5 text decoder: 24 layers = 18 Gated-DeltaNet (linear attention) + 6 gated "
                        "full-attention (layers 3,7,11,15,19,23), hidden 1024, tied embedding (trimmed).",
        "functions": functions,
        "cache_layout": {
            "k_cache/v_cache": f"[full_attn_layer(6), kv_head(2), slot({CTX}), head_dim(256)], float16, row-major. "
                               "Slot s holds the key/value of absolute position s (RoPE already applied to keys). "
                               "Slots >= p0 are ignored by the graph (masked in-graph from position_ids[0]), so they "
                               "need no clearing between conversations.",
            "conv_state": "[linear_layer(18), channel(6144), 3] float16: last 3 inputs of the causal depthwise conv.",
            "rec_state": "[linear_layer(18), head(16), key_dim(128), value_dim(128)] float16: gated-delta state.",
            "host_update_after_call": [
                "n = number of valid tokens in the call, p0 = position_ids[0,0]",
                "k_cache[:, :, p0:p0+n, :] = new_k[:, :, 0:n, :]   (memcpy per (layer, head): n*256 halves, "
                "contiguous because slot is the 3rd axis of a row-major array)",
                "v_cache likewise from new_v",
                "conv_state = new_conv_state; rec_state = new_rec_state   (whole-tensor copy, or swap buffers)",
                "p0 += n",
            ],
            "reset": "new conversation: p0 = 0, conv_state = 0, rec_state = 0 (k/v_cache need no clearing)",
            "rollback": "GDN states cannot be partially rolled back: snapshot conv_state+rec_state (9.9 MB) before "
                        "a verify call; on rejection restore them and re-run the accepted tokens.",
            "max_context": CTX,
        },
        "prefill": "split the prompt into pieces: while > 256 remain use prefill_1024 (pad the last piece), "
                   "otherwise the smallest bucket >= remaining (64/256), padding with position_id -1. "
                   "The logits of the call that contains the last prompt token give the first new token.",
        "decode": "decode with N=1 per token; greedy = argmax of logits[0,0,:]. Ids are trimmed-vocab ids; "
                  "detokenize with tokenizer.json (same ids).",
        "tokenizer": {"file": "tokenizer.json", "kind": "HF tokenizers byte-level BPE, ids already remapped to the "
                      "trimmed vocabulary", "vocab_map": "vocab_map.json new_to_orig[new_id] = original Qwen id",
                      "vocab_size": V},
        "special_tokens": {k: sp[k] for k in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")},
        "stop": {"token_ids": [sp["<|im_end|>"], sp["<|endoftext|>"]],
                 "recommended_guards": ["max_new_tokens per task (cleanup: 2x input tokens + 16; summary: 400)",
                                        "repetition: stop if the last 8 generated tokens already occurred as an 8-gram "
                                        "in the generated text",
                                        "cleanup: stop once the JSON array closes (']' at bracket depth 0)"]},
        "chat_template": {"file": "chat_template.jinja", "non_thinking_prompt":
                          "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                          "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                          "note": "always use the non-thinking form (empty think block), as enable_thinking=False."},
        "sampling": "greedy (argmax) for cleanup and summaries",
    }
    (OUT / "model.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    print("wrote", OUT / "model.json")


if __name__ == "__main__":
    main()
