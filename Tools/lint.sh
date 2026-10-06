#!/bin/zsh
# SwiftLint + Periphery (dead code) for the app and SorokaKit. Usage: zsh Tools/lint.sh [lint|dead|all]  (default all)
# Install: brew install swiftlint periphery
set -euo pipefail
root=${0:A:h:h}
what=${1:-all}

if [[ $what == lint || $what == all ]]; then
  echo "== SwiftLint"
  (cd "$root" && swiftlint lint --quiet) || true
fi

if [[ $what == dead || $what == all ]]; then
  echo "== Periphery: SorokaKit (internal/private)"
  (cd "$root/Packages/SorokaKit" && swift build --build-tests -q && periphery scan --quiet --disable-update-check)
  echo "== Periphery: app (Release build, unsigned)"
  (cd "$root" && periphery scan --quiet --disable-update-check)
fi
