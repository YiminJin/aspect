#!/bin/bash
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
run_case() {
    python3 "$g/run.py" "$w" "$@"
}
run_case serial 1
run_case clean 1 --clean serial
run_case parallel 2
run_case same 1 --resume serial
run_case split 2 --resume serial
run_case joined 1 --resume parallel
run_case corrupt 1 --corrupt
