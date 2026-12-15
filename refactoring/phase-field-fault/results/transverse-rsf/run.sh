#!/bin/bash
# Usage: bash run.sh NEW_OUTPUT_DIRECTORY [AUGUST_BP3_DIRECTORY]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
reference="$here/../../transverse_rsf.py"
output=$1
if [[ $# -gt 1 ]]; then
  archive=$(cd "$2" && pwd)
fi
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
unset PYTHONOPTIMIZE
mkdir "$output"
cd "$output"
export MPLCONFIGDIR="$PWD/mpl"
echo "e2072492edf0153ad042b420511f3fab73620f89d60a1c71844ddb1a77adbb75  $reference" | sha256sum --check
python3 "$reference" > reference.txt
python3 "$here/checks.py" "$reference" > checks.txt
python3 "$here/sections.py" > sections.txt
python3 "$here/appendix.py" > appendix.txt
python3 "$here/experiment.py" > experiment.txt
python3 "$here/plot.py"
if [[ -n ${archive:-} ]]; then
  python3 "$here/archive.py" "$archive" > august.txt
fi
cat experiment.txt
