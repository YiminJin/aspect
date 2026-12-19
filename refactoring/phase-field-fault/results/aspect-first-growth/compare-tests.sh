#!/usr/bin/env bash
# Check the six known failures with identical tests and the last pre-growth core.
set -eu
old=$PWD/build-15f-626901131/replay/build
git diff --exit-code 7996d3d62 31f9811d5 -- include source tests
source <(grep '^ordinary=' refactoring/phase-field-fault/results/test-cleanup/REPRODUCE.md)
for side in prior current; do
    dir=$x/$side
    build=$a
    if test "$side" = prior; then build="$old"; fi
    cmake -S tests -B "$dir" -DAspect_DIR="$build" -DASPECT_BINARY="$build/aspect-release" \
        -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
        -DNUMDIFF_EXECUTABLE="$x/usr/bin/numdiff" > "$x/logs/config-$side" 2>&1
    ctest --test-dir "$dir" -j1 --output-on-failure -R "$ordinary|^pressure_constraint$" \
        > "$x/logs/$side" 2>&1 || tail -10 "$x/logs/$side"
done
python3 - "$x" <<'PY'
from pathlib import Path
import re
import sys
root = Path(sys.argv[1])

def differences(name):
    log = (root/"logs"/name).read_text()
    tests = re.findall(r"\d+ - (\S+) \(Failed\)",log)
    assert len(tests)==6,tests
    result = {}
    for test in tests:
        report, = (root/name/("output-"+test)).glob("*.diff.failed")
        # The last line contains the run-specific path to the files.
        result[test] = report.read_text().split("+++  File")[0]
    return result

before, after = differences("prior"), differences("current")
for test in before:
    print(test,len(before[test]),len(after[test]),before[test]==after[test])
    for line in before[test].rstrip().splitlines():
        print(line.rstrip())
assert before==after and all(before.values())
PY
