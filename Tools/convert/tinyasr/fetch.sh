#!/bin/zsh
# TinyASR models for the packs (packs.json «tinyasr/…»): download from the pinned Hugging Face revision, unpack → out/.
#   zsh Tools/convert/tinyasr/fetch.sh && zsh Tools/install_dev_models.sh
# REVISION must match the library (COMMIT in Tools/build_tinyasr.sh): it reads this format version.
set -euo pipefail
REVISION=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
HERE=${0:A:h}
OUT=$HERE/out
mkdir -p $OUT
# Four downloads at a time; a finished file is kept.
fetch() {
  [[ -s $OUT/$1 ]] && return
  curl -fsSL --retry 5 --retry-all-errors --speed-limit 20000 --speed-time 15 -C - -o $OUT/$1.gz.part \
    "https://huggingface.co/TelegramMessenger/TinyASR/resolve/$REVISION/models/$1.gz"
  gunzip -c $OUT/$1.gz.part > $OUT/$1.part && mv $OUT/$1.part $OUT/$1 && command rm -f $OUT/$1.gz.part
}
files=(silero_vad.onnx {am,ar,be,bg-sr-hr-bs-sl-mk,bn,el,en-es-it-pt,en-km,en-ru-uk,fa,fr-de,gu-bn-pa-si-or-as,he,hi-mr-ur,hu-fi-et,id-ms,ja,ka-hy,kk-ky,ko,ku,lt-lv,mn,my,nl-sv-no-da-is-af,pl-cs-sk,ro-sq,ta-te-kn-ml,tg,th-lo,tk,tr-az,tt-ba,uz,vi,yue,zh}.tzf)
while (( $#files )); do
  for file in $files[1,4]; do fetch $file & done
  wait
  files=($files[5,-1])
done
(cd $OUT && shasum -a 256 -c $HERE/sha256.txt)
