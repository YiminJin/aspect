#!/usr/bin/env bash
# Validate the saved histories in a separate directory. Arguments are
# the Stage 16B build, the new scratch root and this results directory.
set -euo pipefail
base=$(realpath "$1")
r=$(realpath "$2")
b=$(realpath "$3/../first-finite-slip-damage")
mkdir "$r/verify"
ln -s "$base" "$r/baseline"
for name in input controls; do
    ln -s "$base/$name" "$r/$name"
done
for name in input inputs controls main brackets tangent; do
    ln -s "$base/$name" "$r/verify/$name"
done
for n in 8 16; do
    for law in weak strength; do
        key=$n-$law
        mkdir "$r/verify/$key"
        for name in transfer pre1 pre2; do
            ln -s "$base/$key/$name" "$r/verify/$key/$name"
        done
        python3 "$b/driver_checks.py" "$r/verify" "$n" "$law" >"$r/logs/driver-$key"
        python3 "$b/measure.py" "$r/verify" "$n" "$law"
        for file in "$r/verify/$key"/*.csv; do
            cmp "$file" "$base/$key/$(basename "$file")"
        done
    done
done
