#!/usr/bin/env bash
# One CPU per worker. Each job writes only its own directory and logs.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
k=$(dirname "$0")
root=$1
shift
run_branch() {
    local name=$1 dose=$2 end=$3
    shift 3
    local log="$root/logs/${name}_${dose}_${end}"
    echo "$(date -Is) $name $dose $end $*"
    if ! python3 "$k/evolve.py" "$root" "$name" "$dose" --until "$end" "$@" > "$log" 2>&1
    then
        tail -18 "$log"
        return 1
    fi
    tail -1 "$log"
}

for group in "$@"
do
    case "$group" in
        pilot)
            run_branch 3_f_0_split 2 30
            run_branch 3_f_0_split 2 32 --resume
            run_branch 3_f_0_split 2 34 --resume
            run_branch 3_f_0_split -2 34
            ;;
        main)
            for dose in 2 -2
            do
                run_branch 3_f_0_split "$dose" 44 --resume
            done
            for name in 3_p_0 3_m_0
            do
                for dose in 2 -2
                do
                    run_branch "$name" "$dose" 44
                done
            done
            for name in 3_f_0_split 3_p_0
            do
                for dose in 1 -1
                do
                    run_branch "$name" "$dose" 44
                done
            done
            ;;
        space|time)
            mesh=4
            if [[ "$group" == time ]]
            then
                mesh=3h
            fi
            flat="${mesh}_f_0_split"
            python3 "$k/parents.py" "$root" "$flat" > "$root/logs/$flat"
            for name in "$flat" "${mesh}_p_0"
            do
                for dose in 2 -2
                do
                    run_branch "$name" "$dose" 44
                done
            done
            ;;
        *)
            for dose in 2 -2
            do
                run_branch "$group" "$dose" 44
            done
            ;;
    esac
done
