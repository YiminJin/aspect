#!/usr/bin/env bash
# From the worktree root, supply the Release executable, matching checks plugin,
# a fresh data directory and a two-rank MPI launcher. Runs sequentially.
set -euo pipefail
bin=$(realpath "$1")
lib=$(realpath "$2")
w=$(realpath -m "$3")
mpi=$4
d=$(dirname "$(realpath "$0")")
mkdir "$w"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
for law in CZM AT1; do
  for dt in .005 .0025 .00125; do
    python3 -B benchmarks/granite_fault_growth/check_surface_evolution.py "$bin" "$lib" "$w/$law-$dt" --law "$law" --dt "$dt"
  done
done
for layout in k2 k1 d2; do
  flags=()
  if [[ $layout != k1 ]]; then flags+=(--ranks 2 --mpiexec "$mpi"); fi
  if [[ $layout != d2 ]]; then flags+=(--solver 'distributed Krylov'); fi
  for dt in .0025 .00125; do
    python3 -B benchmarks/granite_fault_growth/check_surface_evolution.py "$bin" "$lib" "$w/$layout-$dt" --dt "$dt" "${flags[@]}"
  done
done
control=(python3 -B "$d/control.py" "$bin" "$lib")
python3 -B "$d/prepare.py" "$w/CZM-.005/output" "$w/seed.txt"
python3 -B "$d/prepare.py" "$w/CZM-.005/output" "$w/clean.txt" --tail-factor 0
for dt in .005 .0025 .00125; do
  "${control[@]}" "$w/original-hold-$dt" --dt "$dt" --history hold
  "${control[@]}" "$w/prepared-hold-$dt" --dt "$dt" --history hold --seed "$w/seed.txt"
  "${control[@]}" "$w/prepared-constant-$dt" --dt "$dt" --history constant --seed "$w/seed.txt"
done
for dt in .005 .00125; do
  "${control[@]}" "$w/clean-$dt" --dt "$dt" --history constant --seed "$w/clean.txt"
done
python3 -B "$d/prepare.py" "$w/CZM-.005/output" "$w/tail100.txt" --tail-factor 100
"${control[@]}" "$w/tail100-.00125" --dt .00125 --history constant --seed "$w/tail100.txt"
mpi_flags=(--ranks 2 --mpi "$mpi" --solver 'distributed Krylov')
for dt in .0025 .00125; do
  "${control[@]}" "$w/k2-prepared-$dt" --dt "$dt" --history hold --seed "$w/seed.txt" "${mpi_flags[@]}"
done
for layout in direct k2; do
  flags=()
  prefix=''
  if [[ $layout = k2 ]]; then flags=("${mpi_flags[@]}"); prefix='k2-'; fi
  for history in parent late; do
    label=$prefix
    generation=01
    if [[ $history = late ]]; then label+=late-; generation=03; fi
    parent="$w/${label}parent"
    "${control[@]}" "$parent" --history "$history" --dt .00125 --checkpoint "${flags[@]}"
    for dt in .005 .0025 .00125; do
      if [[ $layout = k2 && $history = parent && $dt = .005 ]]; then continue; fi
      "${control[@]}" "$w/${label}resume-$dt" --history "$history" --dt "$dt" \
        --resume "$parent/output/restart/$generation" "${flags[@]}"
    done
  done
done
python3 -B "$d/matched_fields.py" "$w" "$w/report"
python3 -B "$d/storage.py" "$w"
