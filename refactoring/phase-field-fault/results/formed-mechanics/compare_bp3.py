"""Compare a bounded, twice-restarted BP3 package run with the transport-on baseline."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'unified-stress'))
from compare_package import compare_accepted_steps, compare, frames, read


def main(old, new):
    compare_accepted_steps(old/'bp3-two', new/'bp3-two')
    a, b = (d/'bp3-dense/historical-output' for d in (old, new))
    compare(a, b, through_step=4)
    previous, current = frames(a), frames(b)
    if previous.keys() != current.keys() or len(previous) != 5:
        raise ValueError('Expected five matched accepted frames')
    fields = ('T', 'stress_xx', 'stress_yy', 'stress_xy')
    maximum = dict.fromkeys(fields, 0.)
    for time in sorted(previous):
        ka, va, _ = read(previous[time], fields)
        kb, vb, _ = read(current[time], fields)
        np.testing.assert_array_equal(ka, kb)
        for field in fields:
            np.testing.assert_allclose(vb[field], va[field], rtol=2e-6, atol=1e-5)
            maximum[field] = max(maximum[field], float(np.max(np.abs(vb[field] - va[field]))))
    print('Maximum stored temperature (K) and stress (Pa) differences:', maximum)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    main(args.baseline, args.candidate)
