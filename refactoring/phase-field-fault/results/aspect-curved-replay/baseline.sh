#!/usr/bin/env bash
# Fresh scratch only. Use the original Release build, finite-seed plugin and
# one manufactured rising case.
set -euo pipefail
mkdir -p "$t"/{logs,mpl}
(
  cd "$a"
  sha256sum --quiet -c checksums.sha256
  python3 verify.py
  for gate in loading original coupled; do
    rc=0
    python3 verify.py --strict-"$gate" > "$t/logs/gate-$gate" 2>&1 || rc=$?
    test "$rc" = 1
    grep -Fx "Stage 20C.7 qualification failed under the $gate test." "$t/logs/gate-$gate"
  done
  python3 verify.py --strict-interval
  python3 verify.py --strict-relaxed_scale
) > "$t/logs/baseline"
sed -n '/^cmake -S \. -B/,/^cmake --build "\$a" --target aspect/p; /^cmake -S benchmarks/,/^cmake --build "\$z\/seed"/p' \
  "$b/baseline.sh" > "$t/base.sh"
a=$z/build bash -e "$t/base.sh"
python3 "$b/build.py" patch geometry compile link
manufactured=1 bash "$b/run.sh" fixed_one .08 6 6 1.5625e-8
PYTHONPATH="$b" python3 -c 'import fixed; print(list(fixed.run("fixed_one",6,6)))' > "$t/logs/control"
python3 "$w/build_replay.py"
