#!/usr/bin/env bash
# Serial equivalent of the four single-thread workers. Use from the worktree root.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
g=refactoring/phase-field-fault/results/initial-state-identifiability
y=$(mktemp -d "$PWD/build-18g-XXXXXXXX")
export MPLCONFIGDIR=$y/mpl
mkdir "$y/work" "$y/logs" "$y/data"
echo "Private 18G root $y"
if [[ $# -gt 0 ]]; then
    realpath -e "$1" > "$y/archive"
fi
python3 "$g/hypotheses.py" "$y" prepare
python3 "$g/resistance.py" "$y"
run_trial() {
    python3 "$g/hypotheses.py" "$y" "$1" "$2" "$3" > "$y/logs/$1-$2-$3" 2>&1
}
initial_states() {
    if [[ ! -e "$y/archive" ]]; then
        for k in 1 0.1 10; do run_trial "$1" I "$k"; done
    fi
}
repeat_pair() {
    initial_states "$1"
    for k in 0.1 10; do run_trial "$1" matched "$k"; done
    python3 "$g/observations_18g.py" "$y" "$1" I=1 I=0.1 I=10 matched=0.1 matched=10
}

initial_states 3
for z in 0 -1 1; do run_trial 3 P "$z"; done
python3 "$g/match.py" "$y" bracket
for k in 0.1 10; do python3 "$g/match.py" "$y" "$k"; done
python3 "$g/match.py" "$y" freeze
python3 "$g/native_identity.py" "$y"
python3 "$g/observations_18g.py" "$y" 3 I=1 I=0.1 I=10 P=0 P=-1 P=1 matched=0.1 matched=10
for grid in 4 3h 4s 5 4h; do repeat_pair "$grid"; done
python3 "$g/contact.py" "$y"
python3 "$g/contrast.py" "$y"
python3 "$g/check_tables.py" "$y/data" primary
for grid in w3 w4; do repeat_pair "$grid"; done
python3 "$g/contrast.py" "$y" wide
python3 "$g/check_tables.py" "$y/data"
python3 "$g/figure.py" "$y/data" "$y/data"
