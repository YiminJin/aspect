#!/usr/bin/env bash
# In a fresh, built stationary_cuts plugin directory, with absolute paths.
set -eu
exe=$1
"$exe" --validate stationary.prm > validate.log
{ time "$exe" stationary.prm > run.log; } 2> cost.txt
resume() {
    local target=$1 source=$2
    mkdir -p "$target/restart"
    cp -r "$source/restart/01" "$target/restart/"
    cat > "$target.prm" <<EOF
include stationary.prm
set Output directory = $target
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 1
end
EOF
    { time mpirun --bind-to none -np 2 "$exe" "$target.prm" > "$target.log"; } 2> "$target.cost"
}
resume continued output-stationary-cuts
if [[ $# == 2 ]]; then
    resume legacy "$2/output-stationary-cuts"
fi
