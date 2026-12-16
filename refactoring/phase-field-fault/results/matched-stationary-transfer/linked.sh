#!/usr/bin/env bash
# Arguments are the worktree-local build root and a fresh result directory.
set -eu
here=$(realpath "$(dirname "$0")")
build=$(realpath "$1")
mkdir "$2"
root=$(realpath "$2")
for mode in serial parallel; do
    mkdir "$root/$mode"
    cd "$root/$mode"
    ln -s "$build/input" "$build/probe/libsection_check.release.so" .
    cp "$here/probe.prm" .
    if [[ $mode == serial ]]; then
        "$build/build/aspect-release" --validate probe.prm > validate.log
        { time "$build/build/aspect-release" probe.prm > run.log 2>&1; } 2> cost.txt
    else
        ln -s ../serial .
        { time mpirun --bind-to none -np 2 "$build/build/aspect-release" probe.prm > run.log 2>&1; } 2> cost.txt
    fi
    grep -F 'Invariant section' run.log
done
