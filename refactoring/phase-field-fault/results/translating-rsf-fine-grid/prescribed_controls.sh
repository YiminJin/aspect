#!/usr/bin/env bash
# Replay the pre-retirement bordered oracle with the current prescribed curve.
set -eu
: "${EXE:?Release executable}" "${SDK:?ASPECT CMake build}" "${CONTROL_OUT:?fresh absolute path}"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pilot=benchmarks/growing_fault/nodal_friction
src=$CONTROL_OUT/src/nodal_friction
mkdir -p "$src"
cp "$pilot"/{CMakeLists.txt,operator.cc,loaded.cc} "$src"
cp "$pilot"/../linear_resistance.cc "$src/.."
git show 9299265e0:benchmarks/growing_fault/coupled_newton_correction.cc > "$CONTROL_OUT/archived.cc"
python3 - "$src" "$CONTROL_OUT/archived.cc" <<'PY'
import sys
from pathlib import Path
src, archived = map(Path,sys.argv[1:])
s=archived.read_text()
oracle=s[s.index('    using System'):s.index('    void check_continuity')].rstrip()
oracle=oracle.replace('system.angles.size()', 'system.friction_dofs')
p=src/'loaded.cc'
s=p.read_text().replace('  template <int dim>', '  namespace\n  {\n'+oracle+'\n  }\n\n  template <int dim>',1)
pos=s.index('        const auto candidate=op.assemble_stage')
s=s[:pos]+'''        for (const bool positive : {false,true})
          {
            auto evaluation=op.assemble_stage(x,System::EvaluationMode::linearization);
            if (positive)
              op.use_phase_search_metric(evaluation);
            BorderedReference explicit_rows(op,evaluation.jacobian);
            check_prescribed_rows(op,evaluation,x,explicit_rows,positive);
          }
'''+s[pos:]
p.write_text(s)
PY
cmake -S "$src" -B "$CONTROL_OUT/build" -DAspect_DIR="$SDK"
cmake --build "$CONTROL_OUT/build" -j1
for ranks in 1 2; do
  for solver in direct 'distributed Krylov'; do
    case_dir="$CONTROL_OUT/${solver// /-}-$ranks"
    python3 "$pilot/run.py" "$EXE" "$CONTROL_OUT/build/libnodal_pilot.release.so" "$case_dir" \
      --mode signed-rsf --cells 16 --ranks "$ranks" --speed 0 --solver "$solver"
    test "$(grep -c 'Prescribed oracle' "$case_dir/log")" -eq 6
  done
done
