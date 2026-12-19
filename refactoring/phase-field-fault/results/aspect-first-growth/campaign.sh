#!/usr/bin/env bash
# Build paths and thread environment come from RUN.md. No reference is used here.
set -eu
e=$PWD/refactoring/phase-field-fault/results/aspect-first-growth
cd "$x/case"

simulate () {
    local name=$1 ranks=$2
    python3 "$e/timed.py" mpirun --bind-to none -np "$ranks" "$x/build/aspect" "$name.prm" > "$x/logs/$name" 2>&1
}

checkpoint () {
    cat <<EOF
subsection Checkpointing
 set Steps between checkpoint = 1
 set Number of checkpoints to keep = 32
end
EOF
}

restart () {
    local name=$1 parent=$2 ranks=$3 end=$4 backend=$5 source=$6 observer=${7:-}
    local slot=$((parent%32+1)) number
    printf -v number '%02d' "$slot"
    local saved="$x/$source/restart/$number"
    grep -qx "timestep_number $((parent+1))" "$saved/metadata.txt"
    mkdir "$x/$name"
    mkdir "$x/$name/restart"
    cp -r "$saved" "$x/$name/restart/"
    cat > "$name.prm" <<EOF
include seed.prm
set Output directory = $x/$name
set Resume computation = true
set End time = $end
$(checkpoint)
subsection Checkpointing
 set Resume checkpoint = $slot
end
subsection Solver parameters
 set Growing fault linear solver = $backend
end
EOF
    if test -n "$observer"; then
        cat >> "$name.prm" <<EOF
set Additional shared libraries = $x/probe/libseed_audit.release.so
subsection Time stepping
 set List of model names = finite seed loading, $observer growth
end
EOF
    fi
    simulate "$name" "$ranks"
}

case "$1" in
    ramp)
        test ! -e "$x/direct2"
        "$x/build/aspect" --validate seed.prm > "$x/logs/validate" 2>&1
        cat > direct2.prm <<EOF
include seed.prm
set Output directory = $x/direct2
$(checkpoint)
EOF
        # Keep the two early checkpoints before the ring buffer reuses
        # their slots. Copy only after a subsequent step was published.
        mkdir -p "$x/early/restart"
        simulate direct2 1 &
        job=$!
        for parent in 40 76; do
            printf -v next '%04d' "$((parent+1))"
            printf -v number '%02d' "$((parent%32+1))"
            until test -e "$x/direct2/step$next.bin"; do
                kill -0 "$job" || { wait "$job"; exit 1; }
                sleep 1
            done
            cp -r "$x/direct2/restart/$number" "$x/early/restart/"
        done
        wait "$job"
        ;;
    direct)
        restart pending2 88 2 5.75e-6 direct direct2
        restart formed1 89 1 6e-6 direct pending2
        restart fd1 76 1 4.375e-6 direct early check
        restart veto 87 1 5.75e-6 direct direct2 veto
        ;;
    krylov)
        restart earlympi 40 2 6.5625e-7 'distributed Krylov' early
        restart krylov 87 2 6e-6 'distributed Krylov' direct2
        restart secondK 104 2 8e-6 'distributed Krylov' direct2
        ;;
esac
