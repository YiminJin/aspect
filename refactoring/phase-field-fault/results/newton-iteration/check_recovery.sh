#!/usr/bin/env bash
# Inject a failure in a private copy of the test observer. No solver code or
# installed plugin is edited. Use the same pilot compiler as the two builds.
set -eu
r=$(realpath "$1")
b=$(realpath "$2")
probe=$(realpath -m "$3")
mkdir "$probe"
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
p=benchmarks/growing_fault/nodal_friction
mkdir -p "$probe/src"
cp "$p"/{operator.cc,CMakeLists.txt} "$probe/src/"
cp benchmarks/growing_fault/linear_resistance.cc "$probe/"
awk '
  NR == 2 { print "#include <aspect/simulator.h>" }
  /^ *trial=rates;$/ {
    print "        this->get_pcout() << \"Recovery observer at dt \" << this->get_timestep() << std::endl;"
    print "        if (this->get_timestep() > .0075) throw ExcNonlinearSolverNoConvergence();"
  }
  { print }
' "$p/loaded.cc" > "$probe/src/loaded.cc"
cmake -S "$probe/src" -B "$probe/build" -DAspect_DIR="$b"
cmake --build "$probe/build" -j2
for build in baseline candidate; do
  for mode in retry clean; do
    d=$probe/$build/$mode
    mkdir -p "$d"
    dt=.01
    if [[ $mode == clean ]]; then dt=.005; fi
    cat > "$d/case.prm" <<EOF
include $r/before/small-distributed-r1/case.prm
set Additional shared libraries = $probe/build/libnodal_pilot.release.so
set Output directory = $d/output
set Nonlinear solver failure strategy = cut timestep size
set Maximum time step = $dt
EOF
    "$r/$build/aspect-release" "$d/case.prm" > "$d/log" 2>&1
  done
  test "$(grep -c 'Recovery observer at dt 0.01$' "$probe/$build/retry/log")" = 1
  test "$(grep -c 'Recovery observer at dt 0.005$' "$probe/$build/retry/log")" = 2
  test "$(grep -c 'Repeating the current time step' "$probe/$build/retry/log")" = 1
  for file in "$probe/$build/clean/output/"{nodes-*,ages-*,points-*,returned-*,balance-*,fields-*}.csv; do
    cmp "$file" "$probe/$build/retry/output/${file##*/}"
  done
done
