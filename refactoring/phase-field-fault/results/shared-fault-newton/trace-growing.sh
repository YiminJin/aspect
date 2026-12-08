#!/usr/bin/env bash
# Reuse an expanded one-rank test deck in a fresh output directory, counting
# native assemblies with a debugger breakpoint outside the solver.
set -euo pipefail
exe=$(realpath "$1")
prm=$(realpath "$2")
out=$(realpath -m "$3")
mkdir "$out"
cp "$prm" "$out/case.prm"
echo "set Output directory = $out/output" >> "$out/case.prm"
export ASPECT_SOURCE_DIR="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
# Both implementations expose the same stage arguments and x86-64 calling convention.
symbol=$(nm --defined-only "$exe" | awk '$3 ~ /^_ZNK6aspect12GrowingFault[0-9]+(FaultStageSystem|MidpointSystem)14assemble_stageE.*14EvaluationModeE$/ { print $3 }')
test -n "$symbol"
cat > "$out/assembly-count.gdb" <<'GDB'
# Linux x86-64 SysV ABI, Release executable (no DWARF needed). At entry to
# assemble_stage, registers rdi, rsi, rdx and ecx carry the hidden evaluation
# return storage, this, stage vector reference and EvaluationMode respectively.
set pagination off
set confirm off
set auto-solib-add off
set debuginfod enabled off
GDB
printf 'break *%s\n' "$symbol" >> "$out/assembly-count.gdb"
cat >> "$out/assembly-count.gdb" <<'GDB'
commands
silent
printf "Stage assembly mode %d\n", $ecx
continue
end
run
quit $_exitcode
GDB
DEBUGINFOD_URLS='' gdb -nx -q --batch -iex 'maint set worker-threads 1' -x "$out/assembly-count.gdb" --args "$exe" "$out/case.prm" > "$out/trace.log" 2>&1
grep -q '^Stage assembly mode 2$' "$out/trace.log"
