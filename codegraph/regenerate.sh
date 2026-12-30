#!/usr/bin/env bash
# Regenerates what lies in this directory. Which source it is about stands in
# tesseract.toml, not here.
#
#   regenerate.sh store            tesseract.{rows,residuals,files}.tsv, with ruff
#   regenerate.sh trace <pages>    trace.tsv, from the original run on every page
#   regenerate.sh proposals        harvest/, from the committed files alone
#
# Environment, for the first two:
#   TESSERACT_SRC    a checkout of tesseract-ocr/tesseract at [cpp].commit
#   TESSERACT_BUILD  its build directory, made with clang and
#                      -DCMAKE_BUILD_TYPE=Release -DGRAPHICS_DISABLED=ON
#                      -DCMAKE_CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping"
#   RUFF_DIR         a checkout of AdaWorldAPI/ruff   (default: ../ruff)
#   LIBCLANG_PATH    default /usr/lib/llvm-18/lib
#   LLVM             suffix of the llvm tools         (default: -18)
#   TESSDATA_PREFIX  for the original                 (default: its own)
#
# <pages> holds one PGM a page, named as in cases.tsv. The pages are those of
# olmOCR-bench and are fetched, never committed; cases.tsv is its scores.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
cd "$repo"

cfg() { # cfg KEY: a value of [cpp], a list one element a line
  python3 -I -c '
import sys, tomllib
v = tomllib.load(open(sys.argv[1], "rb"))["cpp"][sys.argv[2]]
for item in v if isinstance(v, list) else [v]: print(item)' "$here/tesseract.toml" "$1"
}
checkout() {
  : "${TESSERACT_SRC:?}" "${TESSERACT_BUILD:?}"
  case "$(git -C "$TESSERACT_SRC" rev-parse HEAD)" in
    "$(cfg commit)"*) ;;
    *) echo "$TESSERACT_SRC is not at $(cfg commit)" >&2; exit 1 ;;
  esac
}
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

case "${1:-}" in
  store)
    checkout
    src="$(cd "$TESSERACT_SRC/src" && pwd)"
    build="$(cd "$TESSERACT_BUILD" && pwd)"
    cfg args | sed "s|{src}|$src|; s|{build}|$build|" >"$tmp/args"
    units="$(cfg units | sed "s|^|$src/|" | paste -sd,)"
    (cd "${RUFF_DIR:-$repo/../ruff}" &&
      CG_FILES="$units" CG_ARGS_FILE="$tmp/args" CG_CRATE="$(cfg crate)" CG_OUT="$tmp/store" \
      CG_STRIP="$src/" LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib/llvm-18/lib}" \
      CARGO_PROFILE_DEV_DEBUG=0 \
      cargo run -q -p ruff_cpp_spo --features libclang --example harvest_codegraph)
    for kind in rows residuals files; do
      cp "$tmp/store/$(cfg crate).$kind.tsv" "$here/"
    done
    ;;
  trace)
    checkout
    pages="$(cd "${2:?pages}" && pwd)"
    export tmp llvm="${LLVM:--18}" bin="$TESSERACT_BUILD/bin/tesseract"
    grep -v '^#' "$here/cases.tsv" | cut -f1 | sed "s|.*|$pages/&.pgm|" |
      xargs -P "$(nproc)" -n1 bash -euc '
        n="$tmp/$(basename "$0" .pgm)"
        LLVM_PROFILE_FILE="$n.raw" "$bin" "$0" "$n" 2>/dev/null
        "llvm-profdata$llvm" merge -sparse "$n.raw" -o "$n.data"
        "llvm-cov$llvm" export "$bin" -instr-profile="$n.data" --skip-expansions \
          --skip-branches >"$n.json"
        rm "$n.raw" "$n.data"'
    cargo run -q --release -p codegraph-propose --bin trace -- \
      "$here" "$(cfg crate)" "$TESSERACT_SRC/src" "$tmp" >"$tmp/trace.tsv"
    mv "$tmp/trace.tsv" "$here/"
    ;;
  proposals) cargo run -q --release -p codegraph-propose --bin propose -- "$repo" ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
