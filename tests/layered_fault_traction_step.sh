#!/usr/bin/env python3
"""Use the installed review's projection and endpoint checks in CTest."""
from contextlib import redirect_stdout
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks/layered_moving_fault"))
from check_review import check_projection_veto

with redirect_stdout(sys.stderr):
    check_projection_veto(Path("output-layered_fault_traction_step"), sys.stdin.read())
print('The returned fault stress required another Stokes assembly before publication.')
