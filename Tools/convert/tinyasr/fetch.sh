#!/bin/zsh
# TinyASR models for the packs (packs.json «tinyasr/…»): download from the pinned Hugging Face revision, unpack → out/.
#   zsh Tools/convert/tinyasr/fetch.sh && zsh Tools/install_dev_models.sh
# REVISION must match the library (COMMIT in Tools/build_tinyasr.sh): it reads this format version.
set -euo pipefail
REVISION=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
HERE=${0:A:h}
OUT=$HERE/out
mkdir -p $OUT
for file in en-ru-uk.tzf fr-de.tzf en-es-it-pt.tzf silero_vad.onnx; do
  [[ -s $OUT/$file ]] && continue
  curl -fsSL "https://huggingface.co/TelegramMessenger/TinyASR/resolve/$REVISION/models/$file.gz" | gunzip > $OUT/$file.part
  mv $OUT/$file.part $OUT/$file
done
(cd $OUT && shasum -a 256 -c $HERE/sha256.txt)
