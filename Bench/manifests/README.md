# Benchmark manifests

Lists of test clips with reference texts. The audio is not in git: `Bench/DATA.md` says how to download it. The texts
come from these datasets and keep their licenses, whatever license the rest of the repository has.

| Files | Dataset | License | Changes |
|---|---|---|---|
| `fleurs_*`, `turn_fleurs_ru` | [FLEURS](https://huggingface.co/datasets/google/fleurs), Google | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | subsets, converted to JSONL; `_q30`/`_q40` point at quieter copies of the audio; `turn_*` cut or joined |
| `golos_*`, `turn_golos_ru` | [Golos](https://github.com/salute-developers/golos), SberDevices, through [bond005/sberdevices_golos_10h_crowd](https://huggingface.co/datasets/bond005/sberdevices_golos_10h_crowd) and [_100h_farfield](https://huggingface.co/datasets/bond005/sberdevices_golos_100h_farfield) | [Public license with attribution and conditions reserved](https://github.com/salute-developers/golos/blob/master/license/en_us.pdf) (a rework of CC BY-SA 4.0: adapted material keeps the same terms) | subsets, converted to JSONL; `turn_*` cut or joined |
| `librispeech_*` | [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | random subsets, converted to JSONL |
| `diar_ami` | [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | file names only |
| `diar_ytru` | [leshinsky/ru-youtube-diarization](https://huggingface.co/datasets/leshinsky/ru-youtube-diarization) | Apache 2.0 | file names and offsets only |
| `diar_ru`, `calls_mix` | Russian LibriSpeech and LibriSpeech, mixed by `Bench/scripts` | see the sources | file names and speaker numbers only |
| `tts_*`, `turn_hesitant_ru`, `bias_terms_ru.txt` | written for this project, read by macOS voices | none of the above | |

The same attributions cover text from these sets quoted in `Tools/convert/*/results`, `out/` and `RESULTS*.md`. The short
clips in `Tools/convert/smart_turn/out` (`fixtures/`, `reference.npz`) are read by macOS voices, not by people.
