#!/usr/bin/env bash
# Execute normal ASPECT inputs. Set x to a fresh run root, w to a native
# output directory, and a to the Release build as in RUN.md.
set -eu
root=$PWD
time_tool="$root/refactoring/phase-field-fault/results/aspect-first-growth/timed.py"
cd "$x/case"
name=$1
input=hold.prm
ranks=1
keep=64
options=
case "$name" in
    A) ;;
    B) options='subsection Finite seed
  set Schedule refinement = 2
end' ;;
    C) options='subsection Geometry model
  subsection Box
    set X repetitions = 48
    set Y repetitions = 32
  end
end' ;;
    cap) input=seed.prm; options='set Maximum time step = 1.25e-7' ;;
    ramp) input=seed.prm ;;
    *) echo "Unknown calculation $name" >&2; exit 2 ;;
esac
mkdir "$w/$name"
cat > "$name.prm" <<EOF
include $input
set Output directory = $w/$name
subsection Checkpointing
  set Number of checkpoints to keep = $keep
  set Steps between checkpoint = 1
end
$options
EOF
"$a/aspect" --validate "$name.prm" > "$x/logs/$name.validate" 2>&1
python3 "$time_tool" mpirun --bind-to none -np "$ranks" "$a/aspect" "$name.prm" > "$x/logs/$name" 2>&1
