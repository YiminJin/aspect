#!/usr/bin/env bash
# Run from the isolated repository root with t set to a new disk-backed directory.
set -euo pipefail
: "${t:?Set an absolute disk scratch path}"
c=refactoring/phase-field-fault/results/aspect-curved-hold-controls
source refactoring/phase-field-fault/results/aspect-curved-hold/env.sh
export PYTHONPATH="$t:$PWD/$v" XDG_CACHE_HOME="$t/cache"
export BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1
mkdir -p "$t/cache"
run_one() {
    local name=$1
    shift
    python3 -u "$@" >"$t/logs/$name" 2>&1 || {
        tail -30 "$t/logs/$name" >&2
        exit 1
    }
    tail -1 "$t/logs/$name"
}
run_one prepare "$v/prepare.py"
run_one inputs "$c/sources.py"
patch -o "$t/control_audit.py" "$t/lib/aspect-curved-trbdf2/audit_tr.py" < "$c/control.patch"
run_one reference "$c/fork.py"
for label in coarse fine; do
    run_one "B-$label" "$c/controls.py" B "$label"
    run_one "C-$label" "$c/controls.py" C "$label"
    run_one "cold-$label" "$c/controls.py" cold "$label"
done
run_one window "$c/at_stop.py"
run_one comparison "$c/compare_hold.py"
run_one direct "$c/direct_check.py"
run_one review "$c/review.py"
run_one figure "$c/figure.py" "$t/tables" "$t/controls.png"
