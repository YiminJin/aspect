#!/usr/bin/env python3
"""Both first corrections must finish before the nonlinear iteration limit aborts the step."""
import re
import sys

log = sys.stdin.read()
attempts = log.split('retrying cold at the same timestep.')
if len(attempts) != 2 or log.count('*** Timestep 1:') != 1 or '*** Timestep 2:' in log:
    sys.exit('Expected one cold retry at the original timestep')
starts = re.findall(r'First midpoint phase working set: ([^\n]+)\n\s+Growing FGMRES iterations', log)
if len(starts) != 2 or not starts[0].startswith('Phase metric predicts ') or starts[1] != 'cold':
    sys.exit(f'Unexpected first corrections: {starts}')
print('The predicted correction converged, then the solver retried cold at the same timestep.')
