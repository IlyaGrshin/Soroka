#!/usr/bin/env python3
"""Downloads Russian ASR test sets (HF parquet exports) → Bench/data/<set>/*.{wav,flac} + Bench/manifests/<set>.jsonl.

  fleurs_ru_test         google/fleurs ru_ru test — read speech, punctuated references (CC-BY-4.0)
  golos_crowd_test_1k    bond005/sberdevices_golos_10h_crowd test, random 1000 utterances (seed 0)
  golos_farfield_test    bond005/sberdevices_golos_100h_farfield test — far-field microphone
  fleurs_en_test         google/fleurs en_us test — read speech, punctuated references
  fleurs_{uk,de,fr,es,it,pt}_test_100  google/fleurs test, random 100 each (seed 0)
  fleurs_<code>_head_100  google/fleurs test, the other TinyASR languages (FLEURS_HEAD): the first 100 recordings of the original
                         archive (random file names, so a random sample), without downloading the rest
  librispeech_{clean,other}_test_500   openslr/librispeech_asr test, random 500 each (CC-BY-4.0)

Audio bytes are written as-is (AVFoundation in soroka-bench reads wav/flac directly).
usage: uv run --with pyarrow scripts/fetch_datasets.py [--only fleurs_ru_test ...]
"""
import argparse
import io
import json
import random
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
HF = "https://huggingface.co/datasets"
# parquet-convert commits (refs/convert/parquet moves, and Hugging Face drops the old convert commits): FLEURS and
# Golos farfield re-pinned 2026-12-15 (same parquet bytes for FLEURS; Golos farfield repacked, every wav still matches);
# the others pinned 2026-11-06. data.sha256 holds the resulting files

FLEURS = f"{HF}/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data"
# Language code in Soroka (`Language`) → FLEURS config. Not in FLEURS: si, sq, tk, tt, ba, nn, kmr.
FLEURS_HEAD = {
    "am": "am_et", "ar": "ar_eg", "as": "as_in", "az": "az_az", "be": "be_by", "bg": "bg_bg", "bn": "bn_in",
    "bs": "bs_ba", "ckb": "ckb_iq", "cs": "cs_cz", "da": "da_dk", "el": "el_gr", "et": "et_ee", "fa": "fa_ir",
    "fi": "fi_fi", "gu": "gu_in", "he": "he_il", "hi": "hi_in", "hr": "hr_hr", "hu": "hu_hu", "hy": "hy_am",
    "id": "id_id", "is": "is_is", "ja": "ja_jp", "ka": "ka_ge", "kk": "kk_kz", "km": "km_kh", "kn": "kn_in",
    "ko": "ko_kr", "ky": "ky_kg", "lo": "lo_la", "lt": "lt_lt", "lv": "lv_lv", "mk": "mk_mk", "ml": "ml_in",
    "mn": "mn_mn", "mr": "mr_in", "ms": "ms_my", "my": "my_mm", "nb": "nb_no", "nl": "nl_nl", "or": "or_in",
    "pa": "pa_in", "pl": "pl_pl", "ro": "ro_ro", "sk": "sk_sk", "sl": "sl_si", "sr": "sr_rs", "sr-Latn": "sr_rs", "sv": "sv_se",
    "ta": "ta_in", "te": "te_in", "tg": "tg_tj", "th": "th_th", "tr": "tr_tr", "ur": "ur_pk", "uz": "uz_uz",
    "vi": "vi_vn", "yue": "yue_hant_hk", "zh-Hans": "cmn_hans_cn", "af": "af_za",
}

SETS = {
    "fleurs_ru_test": {
        "urls": [f"{HF}/google/fleurs/resolve/d5f215a493cfee7cb1c6cf53fca907904cd02f61/ru_ru/test/0000.parquet"],
        "text": "transcription", "punct": "raw_transcription", "domain": "fleurs", "sample": None,
    },
    "golos_crowd_test_1k": {
        "urls": [f"{HF}/bond005/sberdevices_golos_10h_crowd/resolve/c534260970a8b77054552c528ebd23943f4019de/default/test/000{i}.parquet"
                 for i in range(2)],
        "text": "transcription", "punct": None, "domain": "golos_crowd", "sample": 1000,
    },
    "golos_farfield_test": {
        "urls": [f"{HF}/bond005/sberdevices_golos_100h_farfield/resolve/1a2a022bc74b056732c5757db25ac5b5742a5140/default/test/0000.parquet"],
        "text": "transcription", "punct": None, "domain": "golos_farfield", "sample": None,
    },
    "fleurs_en_test": {
        "urls": [f"{HF}/google/fleurs/resolve/d5f215a493cfee7cb1c6cf53fca907904cd02f61/en_us/test/0000.parquet"],
        "text": "transcription", "punct": "raw_transcription", "domain": "fleurs", "sample": None, "lang": "en",
    },
    # The other dictation languages (TinyASR): 100 random clips each.
    **{f"fleurs_{lang}_test_100": {
        "urls": [f"{HF}/google/fleurs/resolve/d5f215a493cfee7cb1c6cf53fca907904cd02f61/{config}/test/0000.parquet"],
        "text": "transcription", "punct": "raw_transcription", "domain": "fleurs", "sample": 100, "lang": lang,
    } for lang, config in {"uk": "uk_ua", "de": "de_de", "fr": "fr_fr", "es": "es_419", "it": "it_it", "pt": "pt_br"}.items()},
    **{f"fleurs_{lang}_head_100": {
        "urls": [f"{FLEURS}/{config}"], "head": 100,
        "text": "transcription", "punct": "raw_transcription", "domain": "fleurs", "sample": None, "lang": lang,
    } for lang, config in FLEURS_HEAD.items()},
    "librispeech_clean_test_500": {
        "urls": [f"{HF}/openslr/librispeech_asr/resolve/2b9f39377850ffce6bf6358257ae9f84b2349497/clean/test/0000.parquet"],
        "text": "text", "punct": None, "domain": "librispeech_clean", "sample": 500, "lang": "en",
    },
    "librispeech_other_test_500": {
        "urls": [f"{HF}/openslr/librispeech_asr/resolve/2b9f39377850ffce6bf6358257ae9f84b2349497/other/test/0000.parquet"],
        "text": "text", "punct": None, "domain": "librispeech_other", "sample": 500, "lang": "en",
    },
}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # curl -C - resumes partial downloads; --fail surfaces HTTP errors.
    subprocess.run(["curl", "-L", "--fail", "-sS", "-C", "-", "-o", str(dest), url], check=True)


def extension(blob: bytes, path: str | None) -> str:
    if path and "." in path:
        return path.rsplit(".", 1)[1].lower()
    return "flac" if blob[:4] == b"fLaC" else "wav"


def head(url: str, count: int) -> list[dict]:
    """The first recordings of FLEURS' original test.tar.gz with their lines of test.tsv, as parquet-like rows."""
    with urllib.request.urlopen(f"{url}/test.tsv", timeout=20) as response:
        lines = [line.split("\t") for line in response.read().decode().splitlines()]
    texts = {line[1]: line for line in lines}
    rows = []
    with urllib.request.urlopen(f"{url}/audio/test.tar.gz", timeout=20) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in texts:
                continue
            rows.append({"audio": {"bytes": tar.extractfile(member).read(), "path": name},
                         "raw_transcription": texts[name][2], "transcription": texts[name][3]})
            if len(rows) == count:
                break
    return rows


def build(name: str, spec: dict) -> None:
    rows = []
    for i, url in enumerate(spec["urls"]):
        if "head" in spec:
            for attempt in range(5):
                try:
                    rows.extend(head(url, spec["head"]))
                    break
                except (OSError, tarfile.TarError, EOFError) as error:  # a dropped or stalled connection
                    print(f"[{name}] {error!r}, attempt {attempt + 1}", flush=True)
            else:
                raise SystemExit(f"{name}: download failed")
            continue
        part = RAW / name / f"{i:04d}.parquet"
        if not part.exists() or part.stat().st_size == 0:
            print(f"[{name}] downloading part {i} …", flush=True)
            download(url, part)
        table = pq.read_table(part)
        rows.extend(table.to_pylist())
    if spec["sample"] and len(rows) > spec["sample"]:
        rows = random.Random(0).sample(rows, spec["sample"])

    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, row in enumerate(rows):
        audio = row["audio"]
        blob = audio["bytes"]
        ext = extension(blob, audio.get("path"))
        file = out / f"{i:05d}.{ext}"
        if "head" in spec or not file.exists():
            file.write_bytes(blob)
        item = {"id": f"{name}_{i:05d}", "audio": f"../data/{name}/{file.name}", "lang": spec.get("lang", "ru"),
                "domain": spec["domain"], "ref_text": row[spec["text"]]}
        if spec["punct"]:
            item["ref_punct_text"] = row[spec["punct"]]
        lines.append(json.dumps(item, ensure_ascii=False))
    (ROOT / "manifests" / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
    print(f"[{name}] {len(lines)} items → manifests/{name}.jsonl", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SETS))
    a = ap.parse_args()
    for name in a.only or SETS:
        build(name, SETS[name])


if __name__ == "__main__":
    main()
