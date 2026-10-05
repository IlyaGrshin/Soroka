#!/bin/zsh
# Ahead-of-time compile the shipped Neural-Engine models to `<name>.<arch>.aimodelc` next to each `.aimodel`.
# CoreAIRunner (AOTModel) loads it instead of specializing on device: GigaAM rnnt pal6 first load 121 s → ~1 s
# (plus a one-time ANE compiler pass on a fresh device, which the CPU bridge covers). Outputs are bit-identical.
#
#   zsh Tools/aot_compile.sh                 # h16g (M4) — the dev machine
#   zsh Tools/aot_compile.sh h16g h15g h14g  # more architectures for distribution
#   xcrun coreai-build list-architectures --platform macOS   # all names; this device's: AIModel.deviceArchitectureName
#
# ALWAYS name the architectures: without --architecture coreai-build compiles for every supported chip (~22 of them).
# Distribution: one `.aimodelc` per architecture (≈ the .aimodel size each, e.g. GigaAM 192 MB); ship them as
# per-architecture Background Assets packs (or download the one matching AIModel.deviceArchitectureName); a missing
# or mismatching one (other chip, damaged, built from an older .aimodel) falls back to JIT automatically.
#
# Not compiled here, on purpose:
#   - CPU runners (Silero VAD, LS-EEND, pyannote, RNN-T decoder/joint steps): coreai-build has no CPU target
#     (`--preferred-compute none` puts Silero on the GPU); they stay JIT (0.06–0.25 s; pyannote segmentation 90 s →
#     CoreAIRunner.prewarm in the background).
#   - Parakeet Unified pal6: its 10 functions compile to a 9.6 GB .aimodelc and load in ~25 s either way (the weights
#     are not shared across functions). Split the asset per use first (offline buckets / one streaming latency).
# Skips a model whose .aimodelc is up to date (metadata sourceHash == the asset's main.hash). Nothing is deleted.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${SOROKA_CONVERT_DIR:-$ROOT/Tools/convert}"
ARCHS=("$@")
(( ${#ARCHS} )) || ARCHS=(h16g)

ASSETS=(
  "$MODELS/gigaam/out/e2e_rnnt_pal6/gigaam_v3_e2e_rnnt_fp16_ane.aimodel"   # RU dictation + captions encoder (ANE)
  "$MODELS/smart_turn/out/smart_turn_v3_2_fp16.aimodel"                    # end-of-turn detector (ANE)
)

hexhash() { xxd -p -c 64 "$1/main.hash" | tr '[:lower:]' '[:upper:]'; }
built_from() { sed -n 's/.*"sourceHash" *: *"\([0-9A-Fa-f]*\)".*/\1/p' "$1/metadata.json" 2>/dev/null | tr '[:lower:]' '[:upper:]'; }

for asset in "${ASSETS[@]}"; do
  [[ -d "$asset" ]] || { echo "skip (missing): $asset"; continue; }
  dir="${asset:h}"; base="${${asset:t}%.aimodel}"
  for arch in "${ARCHS[@]}"; do
    out="$dir/$base.$arch.aimodelc"
    if [[ -d "$out" && "$(built_from "$out")" == "$(hexhash "$asset")" ]]; then
      echo "up to date: ${out:t}"; continue
    fi
    echo "compiling ${asset:t} for $arch…"
    start=$SECONDS
    xcrun coreai-build compile "$asset" --platform macOS --preferred-compute neural-engine \
      --architecture "$arch" --output "$dir" 2>&1 | grep -v -E '^(warning|error): (loc|#aicode)' || true
    [[ -d "$out" ]] || { echo "FAILED: $out"; exit 1; }
    echo "  → ${out:t} ($(du -sh "$out" | cut -f1), $((SECONDS - start)) s)"
  done
done
