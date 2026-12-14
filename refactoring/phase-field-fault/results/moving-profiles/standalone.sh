#!/usr/bin/env bash
# One worker. The first argument must be a fresh directory.
set -eu
g=$(realpath "$(dirname "$0")")
two=$g/../stationary-sections
w=$(realpath -m "$1")
export PYTHONPATH=$g:$two:$g/../transverse-mechanics
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$w"
python3 -B "$two/checks.py" "$w/controls"
for name in patch perturbed rank; do cmp "$two/tables/$name.csv" "$w/controls/$name.csv"; done
python3 -B - "$w/controls" "$two/tables" <<'PY'
import csv
from pathlib import Path
import sys

from experiment import suite, run

out, tables = map(Path, sys.argv[1:])
for args in suite("axes"):
    if args[:2] == ("fine", "wave"):
        run(out, *args)
for law in ("L", "R"):
    archived = [r for r in csv.DictReader((tables/"ledger.csv").open())
                if r["law"] == law and r["case"] == "wave"]
    measured = list(csv.DictReader((out/f"wave-fine-{law}-ledger.csv").open()))
    assert len(archived) == len(measured) == 64
    for original, now in zip(archived, measured):
        for key in original:
            if key not in ("case", "law"):
                assert float(original[key]) == float(format(float(now[key]), ".11g")), key
    print(law, "matched all stationary steps")
PY
for test in balance carry crossing layers; do
  python3 -B "$g/$test.py" "$w/tables"
done
python3 -B "$g/wave.py" "$w/wave"
python3 -B "$g/collect.py" "$w/wave" "$w/tables" "$two/tables"
