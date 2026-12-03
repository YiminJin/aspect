"""Compare the single repaired replay to the previously accepted Newton frame."""
import csv
from pathlib import Path
import sys
import numpy as np

old, new, log=(Path(a) for a in sys.argv[1:])
name="granite-strips-0208.csv"
a,b=(np.genfromtxt(d/name,delimiter=",",names=True) for d in (old,new))
for field in ("time_s","section","xi","formed","slip","beta"):
    np.testing.assert_array_equal(a[field],b[field])
np.testing.assert_array_equal(b["section"],np.arange(48))
np.testing.assert_allclose(a["V"],b["V"],atol=1e-11,rtol=1e-7)
np.testing.assert_allclose(a["age_s"],b["age_s"],atol=1e-11,rtol=1e-7)
for k in (0,1):
    name=f"granite-phase-0208-r{k}.csv"
    assert (old/name).read_bytes()==(new/name).read_bytes()
text=log.read_text()
assert text.count("Repeating the current time step")==1
assert "Midpoint friction rejected strip 19" in text and "dt 1.83085e-06 s" in text
print(f"208 clock {b['time_s'][0]:.17g} s, max absolute rate difference {max(abs(b['V']-a['V'])):.12g} m/s, age difference {max(abs(b['age_s']-a['age_s'])):.12g} s; ID/formation/slip/angle and two complete phase shards identical")
