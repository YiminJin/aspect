#!/usr/bin/env bash
# Run from the integration root. All generated output goes to new local scratch.
set -euo pipefail
export r=refactoring/phase-field-fault/results
export s=$r/aspect-curved-spread w=$r/aspect-curved-replay a=$r/aspect-curved-loading
export b=$r/aspect-curved-entry
export t
t=$(mktemp -d /tmp/aspect-spread-check.XXXXXXXX)
export z=$t old=$t prior=$t prev=$t MPLCONFIGDIR=$t/mpl
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_PROC_BIND=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
unset PYTHONOPTIMIZE
mkdir -p "$t"/{mpl,logs,seed,fe}
echo "Read-only replay scratch $t"
(cd "$s" && sha256sum --quiet -c checksums.sha256)
bash "$s/baseline.sh" > "$t/logs/baseline"
cmp "$t/logs/baseline" "$s/data/inputs/baseline.txt"
python3 -u "$s/verify20.py" | tee "$t/logs/recheck"
cmp "$t/logs/recheck" "$s/data/recheck.txt"
python3 -u "$s/localization.py" "$s/data" "$t/search"
diff -r "$s/data/search" "$t/search"
python3 -u "$s/score20.py" "$s/data" "$t/summary"
diff <(cd "$s/data/summary" && printf '%s\n' *) <(cd "$t/summary" && printf '%s\n' *)
for output in "$t/summary/"*; do
  source="$s/data/summary/${output##*/}"
  if [[ "$output" == *.gz ]]; then
    cmp <(gzip -cd "$output") <(gzip -cd "$source")
  else
    cmp "$output" "$source"
  fi
done
python3 "$s/figure.py" "$s/data" "$t/reach.png"
cmp "$s/reach.png" "$t/reach.png"
echo "Hashes, earlier verdicts, physical records, error tables and figure reproduced."
