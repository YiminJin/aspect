#!/usr/bin/env bash
# One single-thread audit of the retained records. Use fresh disk scratch.
set -euo pipefail
d=refactoring/phase-field-fault
v=$d/results/aspect-curved-hold
source "$v/env.sh"
(cd "$v" && sha256sum --quiet --check checksums.sha256)
(cd "$s" && sha256sum --quiet --check checksums.sha256)
cmp "$s/data/recheck.txt" "$v/data/preflight/recheck"
cmp "$s/data/inputs/baseline.txt" "$v/data/preflight/baseline"
python3 "$v/prepare.py"
python3 "$v/check_front.py" "$s/data/states/"{coarse,fine}/45/end.npz \
  "$v/data/"{coarse,fine,mesh36,mesh48,quad48,time48}/*/end.npz \
  "$v/data/native/ramp45/end.npz" "$v/data/native"/coarse*/end.npz \
  "$v/data/native/free-coarse15/end.npz"
python3 -u "$v/report.py" --input "$v/data" --output "$t/summary" --review --compare "$v/summary"
cmp "$v/hold.png" "$t/hold.png"
python3 "$v/late_audit.py" > "$t/terminal.csv"
cmp "$v/verification/terminal.csv" "$t/terminal.csv"
python3 "$v/compliance.py" > "$t/compliance"
cmp "$v/verification/compliance" "$t/compliance"
python3 -u "$v/search.py" "$v/data" "$t/search"
diff -r "$v/search" "$t/search"
echo 'Stage 20C.10 histories, retained equations, tables and figure reproduced.'
