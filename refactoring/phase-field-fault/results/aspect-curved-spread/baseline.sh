#!/usr/bin/env bash
# Run in the integration checkout with a fresh scratch directory.
set -euo pipefail
(cd "$w" && sha256sum --quiet -c checksums.sha256)
(cd "$a" && sha256sum --quiet -c checksums.sha256)
for v in "$w" "$a"; do
  wc -l "$v/checksums.sha256"
  python3 "$v/verify.py"
done
python3 "$w/verify.py" --strict-loaded
for gate in startup temporal; do
  rc=0
  python3 "$w/verify.py" --strict-"$gate" > "$t/logs/$gate" 2>&1 || rc=$?
  test "$rc" = 1
done
grep -Fx 'Startup half-margin test failed on the relaxed seed.' "$t/logs/startup"
grep -Fx 'Temporal target failed on independently replayed histories.' "$t/logs/temporal"
for gate in loading original coupled; do
  rc=0
  python3 "$a/verify.py" --strict-"$gate" > "$t/logs/$gate" 2>&1 || rc=$?
  test "$rc" = 1
  grep -Fx "Stage 20C.7 qualification failed under the $gate test." "$t/logs/$gate"
done
python3 "$a/verify.py" --strict-interval
python3 "$a/verify.py" --strict-relaxed_scale
echo "Verified earlier positive and negative controls."
