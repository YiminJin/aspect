#!/usr/bin/env bash
# Run from the integration root. z is a new absolute workspace. The optional
# straight replay reads the retained 20B.2 archive u without writing to it.
set -euo pipefail
: "${z:?private work directory}"
export r=refactoring/phase-field-fault/results
q=$r/aspect-curved-quadrature
p=$r/aspect-local-time-control
export a=$z/build
mkdir -p "$z/logs"
(cd "$p" && sha256sum --quiet -c checksums.sha256 && python3 verify.py) > "$z/logs/strict-merged"
sha256sum -c --quiet "$q/SHA256SUMS"
(cd "$r/aspect-endpoint-resolution"
 sha256sum -c --quiet checksums.sha256
 python3 verify.py --evidence > "$z/logs/b2-evidence"
 result=0
 python3 verify.py > "$z/logs/b2-strict" 2>&1 || result=$?
 test "$result" = 1
 grep -qx 'Outstanding comparison failures 4' "$z/logs/b2-strict"
 test "$(grep -c 'witness sign' "$z/logs/b2-strict")" = 4)
cmake -S . -B "$a" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON
cmake --build "$a" --target aspect -j3
cmake -S "$q" -B "$z/c1-plugin" -DAspect_DIR="$a"
cmake --build "$z/c1-plugin" -j2
cmake -S benchmarks/growing_fault/finite_seed -B "$z/seed" -DAspect_DIR="$a"
cmake --build "$z/seed" -j1
bash "$q/run.sh" "$a" "$z/c1-plugin" "$z/static"
python3 "$q/verify.py" "$z/static" "$z/recheck"
python3 - "$q" "$z/recheck" <<'PY'
from pathlib import Path
import csv
import sys
archive, runs = map(Path, sys.argv[1:])
volatile = {"rss_kib", "reduce", "scatter", "fe", "build", "fe_ms", "build_ms",
            "total_ms", "scatter_ms", "reduce_ms", "peak_MiB"}
def numbers(path):
    with path.open() as stream:
        return [{k: v for k, v in row.items() if k not in volatile} for row in csv.DictReader(stream)]
for f in archive.glob("*.csv"):
    assert numbers(f) == numbers(runs/f.name), f
PY

if test -n "${u:-}"; then
  export t=$z
  python3 "$p/test_build.py" compile
  python3 "$p/test_build.py" link
  export z=$t/straight
  mkdir "$z" "$z/logs" "$z/case"
  cp "$u/case"/{libfinite_seed.release.so,hold.prm,seed.prm} "$z/case"
  bash "$p/replay.sh" A397 w399-incoming-1 interior
  python3 "$p/native_checks.py" A397-w399-incoming-1-interior | tee "$t/logs/interior"
  grep -q '0 flags \[\]' "$t/logs/interior"
  export z=$t
fi

(
  export i=$PWD e=$r/aspect-first-growth
  mkdir "$z/straight-ramp"
  cd "$z/straight-ramp"
  cp "$z/seed"/{libfinite_seed.release.so,seed.prm} .
  printf 'include seed.prm\nset End time = 7.5e-7\n' > flat.prm
  "$a/aspect" --validate flat.prm > validate.log 2>&1
  python3 "$i/$e/timed.py" mpirun --bind-to none -np 1 "$a/aspect" flat.prm > run.log 2>&1
  grep 'Stationary attempt\|Termination requested\|Process ' run.log |tail -6
)
