#!/usr/bin/env python3
"""Check first-correction initialization and the accepted oblique-fault trajectory."""
from pathlib import Path
import re
import subprocess
import sys

output = Path('output-growing_fault_phase_prediction')
log = (output / 'log.txt').read_text()
steps = re.split(r'\*\*\* Timestep [1-9]\d*: ', log)[1:]
if len(steps) != 3:
    sys.exit(f'Expected three physical steps, got {len(steps)}')
for i, step in enumerate(steps):
    attempts = step.split('retrying cold at the same timestep.')
    if len(attempts) > 2:
        sys.exit(f'More than one cold retry at step {i+1}')
    for j, attempt in enumerate(attempts):
        starts = re.findall(r'First midpoint phase working set: (.*)', attempt)
        source = 'cold' if j else ('previous accepted step' if i else r'Phase metric predicts [1-9]\d* free phase coefficients')
        if len(starts) != 1 or not re.fullmatch(source, starts[0]):
            sys.exit(f'Unexpected initial phase rows at step {i+1}, attempt {j+1}: {starts}')
        work = re.findall(r'Growing Newton work: directions=(\d+) prescribed_solves=(\d+).* provisional_directions=(\d+)', attempt)
        if len(work) != 1:
            sys.exit(f'Missing direction count at step {i+1}, attempt {j+1}')
        directions, solves, provisional = map(int, work[0])
        if directions < 1 or directions != solves or provisional != int(j == 0):
            sys.exit(f'Unexpected combined Newton work at step {i+1}, attempt {j+1}: {work}')
subprocess.run([sys.executable, Path(__file__).with_name('growing_fault.sh'), '--output', output], check=True)
