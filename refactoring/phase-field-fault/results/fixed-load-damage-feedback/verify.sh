#!/usr/bin/env bash
# From the checkout root with the verified 16C scratch directory.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
export OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
h=$(realpath "$(dirname "$0")")
c=$(realpath "$h/../first-state-distance")
r=$(realpath "$1")
export MPLCONFIGDIR=$r/mpl

pair() {
    local n=$1 law=$2 history=$3 parts=$4
    python3 "$h/hold.py" "$r" "$n" "$law" "$history" "$parts"
    python3 "$c/rows.py" "$r" "$n" "$law" "h$history-$parts"
}

python3 "$c/native.py" "$r" 16 weak hold --parts 4 &
native=$!
for parts in 4 8; do pair 16 weak 1 "$parts"; done
wait "$native"
python3 "$c/match.py" "$r" 16 weak hold
for parts in 4 16 32; do pair 8 weak 1 "$parts"; done
pair 8 weak 4 16
pair 8 strength 1 16
python3 "$h/compare.py" "$r" "$r/hold-data"
python3 "$h/regression.py" "$r/hold-data"
python3 "$h/figure.py" "$r/hold-data"
