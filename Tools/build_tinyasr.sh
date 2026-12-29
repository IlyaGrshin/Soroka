#!/bin/zsh
# TinyASR (Telegram, Apache 2.0: github.com/dkaraush/tinyasr) as a static library for SorokaKit:
#   zsh Tools/build_tinyasr.sh   → Packages/SorokaKit/Vendor/CTinyASR.xcframework (committed, arm64, macOS 15+)
# The app and the packs need the same model format: after changing COMMIT, run the tests and republish the packs that
# hold *.tzf (the library's header says which TZF versions it reads). Needs cargo with the aarch64-apple-darwin target.
set -euo pipefail
COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
ROOT=${0:A:h:h}
OUT=$ROOT/Packages/SorokaKit/Vendor/CTinyASR.xcframework
WORK=$(mktemp -d)

git -C $WORK init -q
git -C $WORK remote add origin https://github.com/dkaraush/tinyasr.git
git -C $WORK config remote.origin.promisor true
git -C $WORK config remote.origin.partialclonefilter blob:none
git -C $WORK sparse-checkout set --no-cone /src/ /include/ /Cargo.toml /LICENSE
git -C $WORK fetch -q --depth 1 --filter=blob:none origin $COMMIT
git -C $WORK checkout -q FETCH_HEAD

(cd $WORK && MACOSX_DEPLOYMENT_TARGET=15.0 cargo build --release --features c-api --target aarch64-apple-darwin)
mkdir -p $WORK/headers
cp $WORK/include/tinyasr.h $WORK/headers/
cat > $WORK/headers/module.modulemap <<'MAP'
module CTinyASR {
    header "tinyasr.h"
    export *
}
MAP
LIB=$WORK/libtinyasr.a
cp $WORK/target/aarch64-apple-darwin/release/libtinyasr.a $LIB
strip -S -x $LIB 2>/dev/null
[[ -e $OUT ]] && mv $OUT $WORK/previous.xcframework
mkdir -p ${OUT:h}
xcodebuild -create-xcframework -library $LIB -headers $WORK/headers -output $OUT
cp $WORK/LICENSE $OUT/LICENSE
du -sh $OUT
