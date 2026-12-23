#!/usr/bin/env bash
# From a fresh environment with the 20C.10 library prepared, or after solving.
# data points to closed blocks. All output goes to disk scratch.
set -eu
data=${data:-$t}
names=(coarse fine mesh48 time48 native even0 even1 even2 shift0 shift1)

python3 -u "$v/native_restart.py" 18 --data "$data"
python3 -u "$v/measure_paths.py" "${names[@]}" --data "$data"
python3 -u "$v/groups.py" "${names[@]}" --data "$data"
python3 -u "$v/projection.py" "$h/data" "$t/measure" "${names[@]}"
python3 -u "$v/rates.py" coarse-fine mesh48-time48 even0-even1 even1-even2 \
    even2-shift1 shift0-shift1 even0-even2 coarse-native --data "$data"
python3 -u "$v/local_return.py" --refined --data "$data"
python3 -u "$v/full_compare.py" suffix --data "$data"
python3 -u "$v/full_compare.py" 48 --data "$data"
# For a read-only archive the native mixed-field comparisons were made before
# packing. Preserve their independently localized times in the combined tables.
if [ "$data" != "$t" ]; then
    cp "$v"/comparisons/native-*.csv.gz "$t/comparisons/"
fi
python3 -u "$v/costs.py" --data "$data" --checks "$t/checks"
python3 -u "$v/tables.py" "${names[@]}"
python3 -u "$v/impacts.py" --data "$data"
mkdir -p "$t/review"
python3 -u "$v/motion.py" "$h/data" "$data" "$t/measure" "$t/comparisons" "$t/review/motion.csv"
python3 -u "$v/figure.py" "$t/measure" "$data/guarded/focus.csv" "$t/recovery.png"
python3 -u "$v/readback.py" "$h/data" "$data" "$t/measure" "$t/review" "${names[@]}"
