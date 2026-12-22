# Source from the integration root. Set src only when using a sparse checkout.
: "${t:?Choose a fresh absolute path on disk}"
export src=${src:-$PWD}
export d=refactoring/phase-field-fault
export h=$src/$d/results/aspect-curved-hold
source "$h/env.sh"
export v=$d/results/aspect-curved-recovery
export r=$src/$d/results s=$src/$d/results/aspect-curved-spread
export w=$src/$d/results/aspect-curved-replay
export ASPECT_SOURCE_DIR=$src PYTHONPATH=$h
test -f "$v/env.sh" && test -f "$h/data/mesh48/16/end.npz" || return 1
