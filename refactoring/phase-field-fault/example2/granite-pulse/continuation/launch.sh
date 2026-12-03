#!/bin/bash
set -u
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cd "$1" || exit 1
test ! -e launcher.stdout || exit 2
date -u +%FT%TZ > launcher.started
mpiexec -n 2 ../../build-granite-pulse/recorder/aspect-release run.prm >launcher.stdout 2>launcher.stderr
rc=$?
printf '%d\n' "$rc" > launcher.exit
date -u +%FT%TZ > launcher.finished
exit "$rc"
