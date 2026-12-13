#!/bin/bash
# Re-run the two small curved cases in batch GDB. Do not time these runs.
set -eu
out=$1
exe=$out/aspect-release
export ASPECT_SOURCE_DIR=$out/prefix DEBUGINFOD_URLS=
mkdir "$out/count"
cd "$out/count"
nm "$exe" > symbols
{
  echo "set pagination off"
  echo "set auto-load off"
  echo "set breakpoint pending on"
  observe() {
    echo "set \$$1 = 0"
    echo "break $2"
    printf 'commands\nsilent\nset $%s = $%s + 1\ncontinue\nend\n' "$1" "$1"
  }
  observe samples "$(awk '$3 ~ /^_ZNK6aspect19FaultStokesCouplingILi2EE11sample_bulk.*SampledCell.*$/ && $3 !~ /[.]/ {print $3}' symbols)"
  observe laws "$(awk '$3 ~ /^_ZNK6aspect13MaterialModel8Rheology16RateStateHistory11at_midpoint/ && $3 !~ /[.]/ {print $3}' symbols)"
  observe reductions MPI_Allreduce
  echo run
  echo 'printf "counts %d %d %d\n",$samples,$laws,$reductions'
} > count.gdb
for method in newton picard; do
  mkdir "$method"
  sed "s|set Output directory = .*|set Output directory = $PWD/$method/output|" "$out/newton/$method/case.prm" > "$method/in.prm"
  gdb -nx -batch -x count.gdb --args "$exe" "$method/in.prm" > "$method/log" 2>&1
  grep -E 'exited normally|^counts' "$method/log"
  cmp "$method/output/tractions-2.csv" "$out/newton/$method/output/tractions-2.csv"
done
