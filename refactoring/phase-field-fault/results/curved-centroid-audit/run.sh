#!/usr/bin/env bash
# Sequential within a worker. An array worker gets one zero-based job.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
root=$1
shift
: "${UMFPACK:?Set the library containing umfpack_dl_solve}"
if (( $# == 0 )); then
    set -- "${SLURM_ARRAY_TASK_ID:?Pass an index or use an array}"
fi
mkdir -p "$root/logs"
status=0
for request in "$@"; do
    index=${request%+}
    [[ $index =~ ^(9|1[0-9]|2[0-3]|27)$ ]]
    flags=()
    if [[ $request == *+ ]]; then flags+=(--resume); fi
    log="$root/logs/$index"
    date -Is
    if python3 "$here/campaign.py" "$root" "$index" "${flags[@]}" >> "$log" 2>&1; then
        echo "Completed job $index"
    else
        echo "Inspect job $index"
        status=1
    fi
    tail -n 2 "$log"
done
exit "$status"
