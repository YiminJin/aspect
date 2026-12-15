#!/bin/bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
r=$(dirname "$here")/overnight-4b-to-6
w=$(realpath "$1")
if [[ $2 == candidate ]]; then
  mkdir "$w/tests" "$w/tests/final"
  ln -s "$w/combined/aspect-release" "$w/tests/final/aspect-release"
  ln -s "$PWD/build-handoff/final/hanging" "$w/tests/final/hanging"
  bash "$r/4c/verify.sh" "$w/tests" ctest > "$w/tests/ctest.log" 2>&1
  bash "$r/4c/verify.sh" "$w/tests" controls > "$w/tests/controls.log" 2>&1
  exit
fi
# Independently reproduce the pressure mismatch on the unmodified build.
base=$w/pressure
mkdir "$base"
cmake -S tests -B "$base/ctest" -DAspect_DIR="$PWD/build-handoff/build" \
  -DASPECT_BINARY="$w/bp/final/aspect-release" -DCMAKE_BUILD_TYPE=Release \
  -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
  -DNUMDIFF_EXECUTABLE="$PWD/build-physical-fields/usr/bin/numdiff" >"$base/configure.log" 2>&1
code=0
ctest --test-dir "$base/ctest" -j1 --output-on-failure -R '^pressure_constraint$' > "$base/log" 2>&1 || code=$?
echo "Baseline pressure_constraint exit $code"
for file in statistics.notime statistics.cmp.notime; do
  cmp "$base/ctest/output-pressure_constraint/$file" "$w/tests/checks/ctest/output-pressure_constraint/$file"
done
tail -7 "$base/log"
