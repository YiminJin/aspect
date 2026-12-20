#!/usr/bin/env bash
# Run one rank or two, normal and reversed, in fresh processes and outputs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
aspect=$(realpath "$1/aspect")
plugin=$(realpath "$2/libsections.release.so")
mkdir "$3"
runs=$(realpath "$3")
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$runs/cache" MPLCONFIGDIR="$runs/mpl" PYTHONDONTWRITEBYTECODE=1
for ranks in 1 2; do
  for nx in 36 48; do
    for order in normal reverse; do
      dest="$runs/$nx-$ranks-$order"
      mkdir "$dest"
      cd "$dest"
      ln -s "$plugin" libsections.release.so
      sed -e "s/X repetitions = 36/X repetitions = $nx/" \
          -e "s/Y repetitions = 24/Y repetitions = $((nx*2/3))/" \
          "$here/case.prm" > case.prm
      if [[ $order == reverse ]]; then touch reverse; fi
      if [[ $ranks == 1 && $order == normal ]]; then
        "$aspect" --validate case.prm >validate.log 2>&1
      fi
      echo "Running $dest"
      mpirun --bind-to none -np "$ranks" "$aspect" case.prm >run.log 2>&1
      test -s summary
    done
  done
done
