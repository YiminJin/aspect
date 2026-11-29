#!/usr/bin/env bash
# Supply a Release installation and a fresh scratch path (both can be relative).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
prefix=$(realpath "$1")
work=$(realpath -m "$2")
mkdir "$work"
cmake -S "$here" -B "$work/plugin" -DAspect_DIR="$prefix/lib/cmake/Aspect"
cmake --build "$work/plugin" -j1
cd "$work"
gzip -dc "$here/seed-granite.hex.gz" > inputs.hex
cat "$here/extreme.hex" >> inputs.hex
printf 'set Dimension = 2\nset Additional shared libraries = %s\n' "$work/plugin/libfriction_replay.release.so" > replay.prm
"$prefix/bin/aspect-release" --validate replay.prm
test "$(wc -l < responses.hex)" = 1652
