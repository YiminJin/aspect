#!/usr/bin/env bash
# Pass the desired index or set SLURM_ARRAY_TASK_ID. No scheduler submission here.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
index=${1:-${SLURM_ARRAY_TASK_ID:?Set a zero-based job index}}
mapfile -t jobs < "$here/jobs.txt"
[[ $index =~ ^[0-9]+$ && $index -lt ${#jobs[@]} ]]
name=${jobs[$index]}
: "${RESULTS:?Use a new writable results parent}"
mkdir -p "$RESULTS"
root=$(mktemp -d "$RESULTS/$name.XXXXXXXX")
mkdir "$root/data"
printf '%s\n' "$root"
cd "$here"
flags=()
if [[ -n ${UMFPACK:-} ]]; then flags+=(--umfpack "$UMFPACK"); fi
if [[ $name != 3_f_0 ]]; then flags+=(--inversion); fi
printf '%s %s\n' "$index" "$name" > "$root/job"
exec > "$root/log" 2>&1
if [[ ${2:-} == dry ]]; then
    python3 propagate.py "$root" "$name" .5 "${flags[@]}"
    python3 propagate.py "$root" "$name" .625 --resume "${flags[@]}"
    exit
fi
python3 propagate.py "$root" "$name" 44 "${flags[@]}"
python3 sections19.py "$root" "$name"
python3 observe19.py "$root" "$name"
python3 release19.py "$root" "$name"
