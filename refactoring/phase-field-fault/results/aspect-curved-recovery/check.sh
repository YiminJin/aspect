#!/usr/bin/env bash
# Verify the retained result in a fresh, disk-backed t. No simulation, no output in the archive.
set -euo pipefail
v=refactoring/phase-field-fault/results/aspect-curved-recovery
source "$v/env.sh"
data=$PWD/$v/data
(cd "$v" && sha256sum --quiet --check checksums.sha256)
bash "$v/preflight.sh"
python3 -u "$v/prior_checks.py"
diff -rq "$t/original" "$v/original"
cmp "$t/prior_rows.csv" "$v/checks/prior_rows.csv"
python3 -u "$v/native_restart.py" 18 --data "$data"
cmp "$t/native_restart.csv" "$v/checks/native_restart.csv"
python3 -u "$v/section_failure.py" "$data/native/coarse18"
python3 -u "$v/cut_precision.py" "$data/native/coarse18"
diff -rq "$t/native_failure" "$v/native_failure"
python3 -u "$v/challenge_checks.py" --data "$data"
cmp "$t/checks/challenges.csv" "$v/checks/challenges.csv"
python3 -u "$v/seed_checks.py" --data "$data"
cmp "$t/checks/seed_checks.csv" "$v/checks/seed_checks.csv"
cmp "$t/checks/split.csv" "$v/checks/split.csv"
python3 -u "$v/local_return.py" --data "$data"
cmp "$t/local_return.csv" "$v/checks/local_return.csv"
python3 -u "$v/local_return.py" --adjacent --data "$data"
cmp "$t/adjacent.csv" "$v/checks/adjacent.csv"
python3 -u "$v/local_return.py" --matched --data "$data"
cmp "$t/matched.csv" "$v/checks/matched.csv"
cmp "$t/conditioning.csv" "$v/checks/conditioning.csv"
python3 -u "$v/costs.py" --data "$data" --checks "$v/checks"
cmp "$t/summary/cost_groups.csv" "$v/summary/cost_groups.csv"
python3 -u "$v/impacts.py" --data "$data" --source "$v"
cmp "$t/summary/held_summary.csv" "$v/summary/held_summary.csv"
cmp "$t/summary/event_intervals.csv" "$v/summary/event_intervals.csv"
names=(coarse fine mesh48 time48 native even0 even1 even2 shift0 shift1)
for name in "${names[@]}"; do
    mkdir -p "$t/measure/$name"
    cp "$v/measure/$name"/{blocks,formations}.csv "$t/measure/$name/"
done
python3 -u "$v/projection.py" "$h/data" "$t/measure" "${names[@]}"
for name in "${names[@]}"; do
    cmp "$t/measure/$name/projection.csv" "$v/measure/$name/projection.csv"
done
python3 -u "$v/rates.py" coarse-fine mesh48-time48 even0-even1 even1-even2 \
    even2-shift1 shift0-shift1 even0-even2 coarse-native --data "$data"
python3 -u "$v/local_return.py" --refined --data "$data"
cmp "$t/refined_sections.csv" "$v/checks/refined_sections.csv"
python3 -u "$v/full_compare.py" 48 --first 32 --last 32 --data "$data"
cmp <(gzip -cd "$t/comparisons/mesh48-32.csv.gz") <(gzip -cd "$v/comparisons/mesh48-32.csv.gz")
python3 -u "$v/tables.py" "${names[@]}" --source "$PWD/$v" --output "$t/summary"
python3 - "$v" "$t" <<'PY'
from pathlib import Path
import gzip
import sys
def records(p):
    return gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()
for group in ("rates","summary"):
    saved,fresh = (Path(d)/group for d in sys.argv[1:])
    assert sorted(p.name for p in saved.iterdir())==sorted(p.name for p in fresh.iterdir()),group
    for f in fresh.iterdir():
        assert records(f)==records(saved/f.name),f.name
    print(group,len(list(fresh.iterdir())),"tables reproduced")
PY
python3 -u "$v/readback.py" "$h/data" "$data" "$PWD/$v/measure" "$t/review" "${names[@]}"
python3 -u "$v/motion.py" "$h/data" "$data" "$v/measure" "$v/comparisons" "$t/review/motion.csv"
cmp "$t/review/motion.csv" "$v/review/motion.csv"
cmp "$t/review/independent.csv" "$v/review/independent.csv"
cmp "$t/review/independent_markers.csv" "$v/review/independent_markers.csv"
cmp "$t/review/independent_peaks.csv" "$v/review/independent_peaks.csv"
python3 -u "$v/figure.py" "$v/measure" "$data/guarded/focus.csv" "$t/recovery.png"
cmp "$t/recovery.png" "$v/recovery.png"
echo '20C.11 record, previous comparison, local return, independent growth checks and figure reproduced.'
