# Bench data: restore

`data/` is gitignored. Its exact state as of 2026-11-06 (macOS 27.2, ffmpeg 9.0.2) is pinned in `data.sha256`
(5735 files, paths relative to `Bench/`). Large, re-downloadable files were removed to free disk space; rebuild them
before benchmarking and check the hashes, or results won't be comparable with `results/`, `baselines/` and `cells.json`.

## Removed and how to rebuild

| Removed | Size | Rebuild |
|---|---|---|
| `data/raw/*` (HF parquet) | 2.8 GB | downloaded by `fetch_datasets.py` |
| `data/{fleurs_ru,fleurs_en}_test`, `golos_{crowd_test_1k,farfield_test}`, `librispeech_{clean,other}_test_500` | 1.35 GB | `uv run --with pyarrow scripts/fetch_datasets.py` (audio bytes copied as-is, sampling `Random(0)`) |
| `data/diar/ytru/{astrology,movie_podcast}.wav`, `*.opus` | 2.2 GB | the `curl` loop in the `make_ytru_set.py` docstring (sources only; excerpts were kept) |

Kept (small, not byte-reproducible: macOS `say` voices and ffmpeg versions change output): `data/tts*`, `data/turn`,
`data/fleurs_ru_test_100_q{30,40}`, `data/diar/ytru/{excerpts,clips,*.json}`, `results/`.

## HF revisions at the time of the snapshot

`fetch_datasets.py` is pinned to the parquet commits below (`refs/convert/parquet` moves); for ytru use the `main`
commit in place of `main` in the curl loop. Every source file at these commits was checked against `data.sha256`
(HF LFS sha256) on 2026-11-06.

| Dataset | parquet commit | main |
|---|---|---|
| google/fleurs | `168de341b3db6859a9bac1c50a2ef5e3b47647e0` | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` |
| bond005/sberdevices_golos_10h_crowd | `c534260970a8b77054552c528ebd23943f4019de` | `e634b6b810e4d30c81b4c6d8262379fe8b9f708c` |
| bond005/sberdevices_golos_100h_farfield | `49e78e61175ea78264c8078aa151ed743b1d4e13` | `c93949f7140beef4adc404e7b54841e957f81c54` |
| openslr/librispeech_asr | `2b9f39377850ffce6bf6358257ae9f84b2349497` | `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1` |
| leshinsky/ru-youtube-diarization | — | `e3aaa8a28211afe56c913fcacb26db029b1fb10e` |

## Steps

```sh
cd Bench
uv run --with pyarrow scripts/fetch_datasets.py
zsh -c 'cd data/diar/ytru && …'          # curl loop from make_ytru_set.py, main → e3aaa8a28211afe56c913fcacb26db029b1fb10e
shasum -a 256 -c data.sha256 --quiet     # silent = identical
git diff --stat manifests/               # fetch_datasets.py rewrites manifests; must be empty
rm -rf data/raw                          # parquet is only a download cache
```
