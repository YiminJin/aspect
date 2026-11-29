#!/usr/bin/env bash
# From the worktree root. Each ASPECT launch refuses an existing output.
set -eu
aspect=$(realpath "$1")
plugin=$(realpath "$2")
runs=$(realpath -m "$3")
mpi=${MPIEXEC:-mpiexec}
mkdir -p "$runs"
bench="$PWD/benchmarks/growing_fault"
driver="$bench/check_midpoint_solvers.py"
failed=0
compare() {
  python3 "$driver" compare "$runs/$1/output" "$runs/$2/output" > "$runs/$1-vs-$2.csv" || failed=1
}
for ranks in 1 2; do
  python3 "$driver" run "$aspect" "$runs/direct-r$ranks" --solver direct --ranks "$ranks" --mpiexec "$mpi"
  python3 "$driver" run "$aspect" "$runs/krylov-r$ranks" --solver 'distributed Krylov' --ranks "$ranks" --mpiexec "$mpi"
  compare "direct-r$ranks" "krylov-r$ranks"
done
compare direct-r1 direct-r2
compare krylov-r1 krylov-r2
python3 "$driver" run "$aspect" "$runs/auto-small" --ranks 2 --mpiexec "$mpi"
compare direct-r2 auto-small
python3 "$bench/run.py" "$aspect" "$plugin" "$runs/lifecycle" --ranks 2 --mpiexec "$mpi" \
  --linear-solver 'distributed Krylov' --restart-linear-solver direct > "$runs/lifecycle.log" || failed=1
for mode in direct krylov; do
  method=direct
  if [[ $mode == krylov ]]; then method='distributed Krylov'; fi
  python3 "$driver" run "$aspect" "$runs/${mode}16" --solver "$method" --nx 16 --steps 1 --ranks 2 --mpiexec "$mpi"
done
compare direct16 krylov16
exit "$failed"
