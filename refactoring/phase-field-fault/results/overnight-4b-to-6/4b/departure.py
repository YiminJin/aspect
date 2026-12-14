"""Check native remainder interpolation against individual polynomial donors."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import legval

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"moving-profiles"))
from mobile import depart, nodes

source = np.zeros((4, 6))
source[0] = legval(nodes, [0, 0, 0, 1])
last = depart(source, -.96)[-1]
print("reverse inflow peak", abs(last).max())
np.testing.assert_array_equal(last, 0.)
for j in range(4):
    source[j] = legval(nodes, [j+1., -j, .5, 1., -.2, j+.25])
for motion in (-6.1, -2., -1.76, -.96, 0., .96, 1.76, 2., 6.1):
    for periodic in (False, True):
        expected = np.zeros_like(source)
        for cell in range(4):
            for i, x in enumerate(nodes):
                position = cell+(x+1)/2-motion
                donor = int(np.floor(position))
                if periodic or 0 <= donor < 4:
                    j = donor % 4
                    expected[cell, i] = legval(2*(position-donor)-1, [j+1., -j, .5, 1., -.2, j+.25])
        np.testing.assert_allclose(depart(source, motion, periodic), expected, rtol=0., atol=1.e-13)
print("18 donor checks passed")
