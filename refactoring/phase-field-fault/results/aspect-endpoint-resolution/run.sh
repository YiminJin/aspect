#!/usr/bin/env bash
# One ordinary Release calculation. x is the verified Stage 20B root.
set -euo pipefail
timer="$PWD/refactoring/phase-field-fault/results/aspect-first-growth/timed.py"
mkdir -p "$u/logs" "$u/case"
for file in hold.prm seed.prm libfinite_seed.release.so; do
  if ! test -e "$u/case/$file"; then cp "$x/case/$file" "$u/case/"; fi
  cmp "$x/case/$file" "$u/case/$file"
done
cd "$u/case"
mkdir "$u/D"
cat > D.prm <<EOF
include hold.prm
set Output directory = $u/D
subsection Finite seed
  set Schedule refinement = 4
end
subsection Checkpointing
  set Number of checkpoints to keep = 64
  set Steps between checkpoint = 1
end
EOF
"$x/build/aspect" --validate D.prm > "$u/logs/D.validate" 2>&1
python3 "$timer" mpirun --bind-to none -np 1 "$x/build/aspect" D.prm > "$u/logs/D" 2>&1
