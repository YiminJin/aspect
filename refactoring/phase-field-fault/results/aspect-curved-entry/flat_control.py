"""Exact straight regression, ignoring only long-double padding bytes."""
from pathlib import Path
import numpy as np
import sys
folder, ref = map(Path, sys.argv[1:3])
inputs = sorted(folder.glob("step*.bin"))
assert len(inputs) == 49
count = 0
for f in inputs:
    x,y = [np.fromfile(p,np.longdouble) for p in (f,ref/f.name)]
    assert np.array_equal(x,y), (f.name,abs(x-y).max(),(x!=y).sum())
    count += len(x)
for key in ['sections','work']:
    name = key+'.txt'
    assert (ref/name).read_bytes().startswith((folder/name).read_bytes())
print('Straight ramp through 0.75 us, states, native fields',len(inputs),count)
