#!/usr/bin/env bash
# After an actual process interruption only. The suffix -sleep selects
# the legacy cost reader for a partial log, regardless of signal cause.
set -euo pipefail
timer="$PWD/refactoring/phase-field-fault/results/aspect-first-growth/timed.py"
parent=$1
slot=$((parent%64+1))
test "$(cat "$u/D/restart/last_good_checkpoint.txt")" = "$slot"
test ! -e "$u/D-sleep"
test ! -e "$u/logs/D-sleep"
python3 "$b/checkpoints.py" "$u" D --step "$parent"
mv "$u/D" "$u/D-sleep"
mv "$u/case/D.prm" "$u/case/D-original.prm"
mv "$u/logs/D" "$u/logs/D-sleep"
mv "$u/logs/D.validate" "$u/logs/D-sleep.validate"
if test -e "$u/logs/check-D"; then mv "$u/logs/check-D" "$u/logs/interrupted-audit"; fi
if test -d "$u/audit/D"; then mv "$u/audit/D" "$u/interrupted-audit"; fi

mkdir -p "$u/D/restart"
cp -r "$u/parents/D/$parent" "$u/D/restart/$(printf '%02d' "$slot")"
# For offline analysis only. ASPECT reads the checkpoint, never the dumps.
for record in "$u/D-sleep"/{step,high,rejected}*.bin; do
  if [[ "$record" =~ ([0-9]{4}).bin$ ]] && ((10#${BASH_REMATCH[1]} <= parent)); then
    ln "$record" "$u/D/"
  fi
done
cp "$u/D-sleep"/geometry*.txt "$u/D/"
for file in work sections; do
  awk -v n="$parent" '$1<=n' "$u/D-sleep/$file.txt" > "$u/D/$file.txt"
done
cd "$u/case"
cat > D.prm <<EOF
include hold.prm
set Resume computation = true
set Output directory = $u/D
subsection Finite seed
  set Schedule refinement = 4
end
subsection Checkpointing
  set Number of checkpoints to keep = 64
  set Steps between checkpoint = 1
  set Resume checkpoint = $slot
end
EOF
"$a/aspect" --validate D.prm > "$u/logs/D.validate" 2>&1
python3 "$timer" mpirun --bind-to none -np 1 "$a/aspect" D.prm > "$u/logs/D" 2>&1
