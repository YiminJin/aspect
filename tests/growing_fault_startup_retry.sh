#!/usr/bin/env python3
"""Both first corrections must finish before the nonlinear iteration limit aborts the step."""
import re
import sys

log = sys.stdin.read()
attempts = log.split('retrying cold at the same timestep.')
if len(attempts) != 2 or log.count('*** Timestep 1:') != 1 or '*** Timestep 2:' in log:
    sys.exit('Expected one cold retry at the original timestep')
starts = []
changes = []
for attempt in attempts:
    source = re.search(r'First midpoint phase working set: ([^\n]+)', attempt)
    if source is None or not re.search(r'Growing FGMRES iterations \d+, prescribed solves 1,', attempt[source.end():]):
        sys.exit('Missing a completed first correction on the prescribed rows')
    changed = re.search(r'First midpoint hint changes (\d+) phase rows', attempt[source.end():])
    if changed is None:
        sys.exit('Missing a comparison between the provisional and cold row prescriptions')
    changes.append(int(changed[1]))
    starts.append(source[1])
if not starts[0].startswith('Phase metric predicts ') or starts[1] != 'cold' or changes[0] == 0 or changes[1] != 0:
    sys.exit(f'Unexpected first corrections {starts} with changed row counts {changes}')
print('The predicted correction converged, then the solver retried cold at the same timestep.')
