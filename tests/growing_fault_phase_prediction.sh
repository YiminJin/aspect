#!/usr/bin/env python3
"""Check first-correction initialization and the accepted oblique-fault trajectory."""
from pathlib import Path
import re
import subprocess
import sys

output = Path('output-growing_fault_phase_prediction')
log = (output / 'log.txt').read_text()
starts = re.findall(r'First midpoint phase working set: (.*)', log)
if len(starts) != 3 or starts[1:] != ['previous accepted step'] * 2:
    sys.exit(f'Expected an initial prediction followed by two accepted working sets, got {starts}')
# The first cold correction takes 63 passes here. Allow a couple of changes
# to the predicted set across floating-point implementations.
first = re.search(r'First midpoint phase working set: Phase metric predicts [1-9]\d* free phase coefficients\s+'
                  r'Growing FGMRES iterations \d+, active-set passes (\d+),', log)
if first is None or int(first[1]) > 3:
    sys.exit('Expected the startup prediction to converge within three active-set passes')
subprocess.run([sys.executable, Path(__file__).with_name('growing_fault.sh'), '--output', output], check=True)
