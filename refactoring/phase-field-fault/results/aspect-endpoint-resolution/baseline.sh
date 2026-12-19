#!/usr/bin/env bash
# Validate the historical record without changing the archived comparison.
set -euo pipefail
old=refactoring/phase-field-fault/results/aspect-sustained-growth
repo=$PWD
(cd "$old" && sha256sum --check --quiet checksums.sha256)
python3 "$old/verify.py" --evidence > "$u/logs/evidence" 2>&1
result=0
python3 "$old/verify.py" > "$u/logs/strict" 2>&1 || result=$?
echo "$result" > "$u/logs/strict.status"
test "$result" = 1
grep -q 'Same-discretization comparison failed' "$u/logs/strict"
python3 - "$old" <<'PY'
import csv,sys
with open(sys.argv[1]+"/data/differences.csv") as f:
    flags = [(r["run"],int(r["step"]),r["stage"],r["quantity"])
             for r in csv.DictReader(f) if r["group"]!="unmatched"]
assert sorted(flags)==[("A",j,"end",k) for j in range(352,359) for k in ("f","tau")]
print("Original strict failures verified",len(flags))
PY
for group in build parents native sleep-recovery; do
  (cd "$x" && sha256sum --check --quiet "$repo/$old/data/$group.sha256")
  echo "$group checked"
done
for name in A B C; do
  (cd "$w/$name" && sha256sum --check --quiet "$x/native/$name.sha256")
  echo "$name checked"
done
for deck in seed.prm hold.prm; do
  cmp "$x/case/$deck" "benchmarks/growing_fault/finite_seed/$deck"
done
